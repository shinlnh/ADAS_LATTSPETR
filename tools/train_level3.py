"""
Standalone trainer for StreamLaneATT (Level 3 unified model).

No mmcv.runner / no MMEngine Runner — pure PyTorch loop.

Features:
  - Mixed precision (AMP)
  - Gradient accumulation (effective batch_size > GPU batch_size)
  - Cosine LR schedule with warmup
  - Param-group LR multipliers (smaller LR for pretrained backbone)
  - Backbone weight init from StreamPETR R50 checkpoint
  - Periodic checkpointing
  - Loss logging to console + TensorBoard

Usage:
    python tools/train_level3.py configs/level3_streamlaneatt.py
"""
import os
import sys
import time
import math
import argparse
import importlib.util

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

# Make project importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from projects.mmdet3d_plugin.models.detectors.stream_lane_att import StreamLaneATT
from projects.datasets import NuScenesOpenLaneV2Dataset, collate_fn


# ───────────────────────────────────────────────────────────────────────── #
def load_config(path: str) -> dict:
    spec = importlib.util.spec_from_file_location('cfg_module', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.config


def build_optimizer(model: nn.Module, opt_cfg: dict):
    backbone_lr_mult = opt_cfg.get('backbone_lr_mult', 0.1)
    base_lr = opt_cfg['lr']

    bb_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if 'backbone' in n:
            bb_params.append(p)
        else:
            other_params.append(p)

    param_groups = [
        {'params': bb_params, 'lr': base_lr * backbone_lr_mult},
        {'params': other_params, 'lr': base_lr},
    ]

    if opt_cfg['type'] == 'AdamW':
        return torch.optim.AdamW(param_groups,
                                 lr=base_lr,
                                 weight_decay=opt_cfg.get('weight_decay', 0.01))
    raise ValueError(f"Unknown optimizer: {opt_cfg['type']}")


def cosine_lr_lambda(step, total_steps, warmup_iters, warmup_ratio, min_lr_ratio):
    if step < warmup_iters:
        return warmup_ratio + (1 - warmup_ratio) * step / max(warmup_iters, 1)
    progress = (step - warmup_iters) / max(total_steps - warmup_iters, 1)
    progress = min(progress, 1.0)
    return min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress))


# ───────────────────────────────────────────────────────────────────────── #
def init_backbone_from_streampetr(model: StreamLaneATT, ckpt_path: str):
    """Load StreamPETR feature extractor weights into the Level 3 model."""
    print(f'Loading StreamPETR feature extractor weights from: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('state_dict', ckpt)

    bb_state = {}
    for k, v in state_dict.items():
        if k.startswith('img_backbone.'):
            new_key = k.replace('img_backbone.', '')
            bb_state[new_key] = v

    missing, unexpected = model.backbone.load_state_dict(bb_state, strict=False)
    print(f'  backbone: loaded {len(bb_state)} | missing {len(missing)} | unexpected {len(unexpected)}')

    neck_state = {
        'lateral_convs.0.weight': state_dict.get('img_neck.lateral_convs.0.conv.weight'),
        'lateral_convs.0.bias': state_dict.get('img_neck.lateral_convs.0.conv.bias'),
        'lateral_convs.1.weight': state_dict.get('img_neck.lateral_convs.1.conv.weight'),
        'lateral_convs.1.bias': state_dict.get('img_neck.lateral_convs.1.conv.bias'),
        'fpn_conv.weight': state_dict.get('img_neck.fpn_convs.0.conv.weight'),
        'fpn_conv.bias': state_dict.get('img_neck.fpn_convs.0.conv.bias'),
    }
    neck_state = {k: v for k, v in neck_state.items() if v is not None}
    missing, unexpected = model.neck.load_state_dict(neck_state, strict=False)
    print(f'  neck:     loaded {len(neck_state)} | missing {len(missing)} | unexpected {len(unexpected)}')

    pe_state = {}
    pe_prefix = 'pts_bbox_head.position_encoder.'
    if pe_prefix + '0.weight' in state_dict:
        pe_state['position_encoder.0.weight'] = state_dict[pe_prefix + '0.weight'].unsqueeze(-1).unsqueeze(-1)
        pe_state['position_encoder.0.bias'] = state_dict[pe_prefix + '0.bias']
        pe_state['position_encoder.2.weight'] = state_dict[pe_prefix + '2.weight'].unsqueeze(-1).unsqueeze(-1)
        pe_state['position_encoder.2.bias'] = state_dict[pe_prefix + '2.bias']

    fpe_prefix = 'pts_bbox_head.featurized_pe.'
    if fpe_prefix + 'conv_reduce.weight' in state_dict:
        pe_state['fpe.0.weight'] = state_dict[fpe_prefix + 'conv_reduce.weight'].unsqueeze(-1).unsqueeze(-1)
        pe_state['fpe.0.bias'] = state_dict[fpe_prefix + 'conv_reduce.bias']
        pe_state['fpe.2.weight'] = state_dict[fpe_prefix + 'conv_expand.weight'].unsqueeze(-1).unsqueeze(-1)
        pe_state['fpe.2.bias'] = state_dict[fpe_prefix + 'conv_expand.bias']

    missing, unexpected = model.position_encoder.load_state_dict(pe_state, strict=False)
    print(f'  3D PE:    loaded {len(pe_state)} | missing {len(missing)} | unexpected {len(unexpected)}')


# ───────────────────────────────────────────────────────────────────────── #
def train_one_epoch(model, loader, optimizer, scheduler, scaler, cfg, epoch, device, log_fn):
    model.train()
    accum = cfg['train']['accumulate_grad_batches']
    grad_clip = cfg['train']['grad_clip']
    log_interval = cfg['train']['log_interval']
    nonfinite_skips = 0

    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    running = {}

    for step, batch in enumerate(loader):
        # Move batch to device
        imgs = batch['imgs'].to(device, non_blocking=True)
        lidar2img = batch['lidar2img'].to(device, non_blocking=True)
        ego_pose = batch['ego_pose'].to(device, non_blocking=True)
        timestamp = batch['timestamp'].to(device, non_blocking=True)
        gt_bboxes_3d = [g.to(device) for g in batch['gt_bboxes_3d']]
        gt_labels_3d = [g.to(device) for g in batch['gt_labels_3d']]
        gt_lanes = [g.to(device) if g is not None else None for g in batch['gt_lanes']]

        img_metas = {
            'lidar2img': lidar2img,
            'pad_h': batch['pad_h'],
            'pad_w': batch['pad_w'],
        }

        with autocast(enabled=cfg['train']['use_amp']):
            losses = model(
                imgs=imgs,
                img_metas=img_metas,
                gt_bboxes_3d=gt_bboxes_3d,
                gt_labels_3d=gt_labels_3d,
                gt_lanes=gt_lanes,
                ego_pose=ego_pose,
                timestamp=timestamp,
                scene_token=batch['scene_token'],
                mode='train',
            )
            total = losses['total_loss'] / accum

        if not torch.isfinite(total):
            nonfinite_skips += 1
            stats = {
                k: (float(v.detach().cpu()) if torch.is_tensor(v) and v.numel() == 1 else v)
                for k, v in losses.items()
            }
            log_fn(
                f'Non-finite loss at epoch {epoch}, step {step+1}; '
                f'skipping update. losses={stats}'
            )
            optimizer.zero_grad(set_to_none=True)
            if hasattr(model, 'obj_memory'):
                model.obj_memory._reset_state()
            if hasattr(model, 'lane_memory'):
                model.lane_memory._reset_state()
            if nonfinite_skips > cfg['train'].get('max_nonfinite_skips', 20):
                raise RuntimeError('Too many non-finite losses; stopping training.')
            continue

        if scaler is not None:
            scaler.scale(total).backward()
        else:
            total.backward()

        if (step + 1) % accum == 0:
            stepped = False
            if scaler is not None:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip, error_if_nonfinite=False)
                if torch.isfinite(grad_norm):
                    scaler.step(optimizer)
                    stepped = True
                else:
                    nonfinite_skips += 1
                    log_fn(
                        f'Non-finite grad norm at epoch {epoch}, step {step+1}; '
                        f'skipping optimizer step.')
                    if hasattr(model, 'obj_memory'):
                        model.obj_memory._reset_state()
                    if hasattr(model, 'lane_memory'):
                        model.lane_memory._reset_state()
                scaler.update()
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip, error_if_nonfinite=False)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                    stepped = True
                else:
                    nonfinite_skips += 1
                    log_fn(
                        f'Non-finite grad norm at epoch {epoch}, step {step+1}; '
                        f'skipping optimizer step.')
                    if hasattr(model, 'obj_memory'):
                        model.obj_memory._reset_state()
                    if hasattr(model, 'lane_memory'):
                        model.lane_memory._reset_state()
            optimizer.zero_grad(set_to_none=True)
            if stepped:
                scheduler.step()
            if nonfinite_skips > cfg['train'].get('max_nonfinite_skips', 20):
                raise RuntimeError('Too many non-finite updates; stopping training.')

        # Accumulate stats
        for k, v in losses.items():
            if isinstance(v, torch.Tensor) and v.numel() == 1:
                running[k] = running.get(k, 0.) + v.item()

        if (step + 1) % log_interval == 0:
            elapsed = time.time() - t0
            iter_per_sec = log_interval / elapsed
            lr = optimizer.param_groups[1]['lr']
            stats = ' | '.join([
                f'{k}={v / log_interval:.4f}' for k, v in running.items()
            ])
            log_fn(
                f'Epoch {epoch} [{step+1}/{len(loader)}] '
                f'lr={lr:.2e} {iter_per_sec:.2f}it/s | {stats}'
            )
            t0 = time.time()
            running = {}


# ───────────────────────────────────────────────────────────────────────── #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str, help='Path to Python config file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Optional resume-from checkpoint path')
    parser.add_argument('--resume-model-only', action='store_true',
                        help='Load model weights from --resume but rebuild optimizer/scheduler')
    args = parser.parse_args()

    cfg = load_config(args.config)
    work_dir = cfg['train']['work_dir']
    os.makedirs(work_dir, exist_ok=True)

    # Logger
    log_path = os.path.join(work_dir, 'train.log')
    log_file = open(log_path, 'a')
    def log_fn(msg):
        print(msg)
        log_file.write(msg + '\n')
        log_file.flush()

    log_fn(f'\n{"="*70}\nStreamLaneATT — Level 3 Training\n{"="*70}')
    log_fn(f'Config: {args.config}')
    log_fn(f'Work dir: {work_dir}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log_fn(f'Device: {device}')
    if device.type == 'cuda':
        log_fn(f'GPU: {torch.cuda.get_device_name(0)}')

    # ---- Datasets ----
    train_ds = NuScenesOpenLaneV2Dataset(
        nusc_pkl=cfg['data']['train_pkl'],
        openlanev2_root=cfg['data']['openlanev2_root'],
        data_root=cfg['data']['nusc_data_root'],
        img_size=cfg['data']['img_size'],
        num_lane_points=cfg['data']['num_lane_points'],
        max_lanes=cfg['data']['max_lanes'],
        with_lane=cfg['data']['with_lane'],
        split='train',
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg['train']['batch_size'],
        num_workers=cfg['train']['num_workers'],
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg['train'].get('persistent_workers', False),
        prefetch_factor=cfg['train'].get('prefetch_factor', 2)
            if cfg['train']['num_workers'] > 0 else None,
    )
    log_fn(f'Train samples: {len(train_ds)}')

    # ---- Model ----
    model = StreamLaneATT(cfg['model']).to(device)

    # Pretrained backbone init
    load_from = cfg['train'].get('load_from')
    if load_from and os.path.exists(load_from) and cfg['train'].get('load_backbone_only', True):
        init_backbone_from_streampetr(model, load_from)

    # ---- Optimizer + scheduler ----
    optimizer = build_optimizer(model, cfg['train']['optimizer'])
    total_iters = len(train_loader) * cfg['train']['num_epochs'] // cfg['train']['accumulate_grad_batches']
    sched_cfg = cfg['train']['lr_scheduler']
    lr_lambda = lambda step: cosine_lr_lambda(
        step, total_iters,
        sched_cfg['warmup_iters'], sched_cfg['warmup_ratio'], sched_cfg['min_lr_ratio'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = GradScaler(
        init_scale=cfg['train'].get('amp_init_scale', 2. ** 16),
        growth_interval=cfg['train'].get('amp_growth_interval', 2000),
    ) if cfg['train']['use_amp'] else None

    # ---- Resume ----
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        start_epoch = ckpt['epoch'] + 1
        if args.resume_model_only or 'optimizer' not in ckpt:
            log_fn(f'Loaded model weights from {args.resume}; rebuilt optimizer/scheduler')
        else:
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
            if scaler is not None and 'scaler' in ckpt:
                scaler.load_state_dict(ckpt['scaler'])
            log_fn(f'Resumed from epoch {start_epoch}')

    log_fn(f'Total trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M')

    # ---- Train loop ----
    for epoch in range(start_epoch, cfg['train']['num_epochs']):
        log_fn(f'\n=== Epoch {epoch} ===')
        train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            cfg, epoch, device, log_fn)

        # Save checkpoint
        if (epoch + 1) % cfg['train']['save_interval'] == 0:
            ckpt_path = os.path.join(work_dir, f'epoch_{epoch:03d}.pth')
            checkpoint = {
                'epoch': epoch,
                'model': model.state_dict(),
                'config': cfg,
            }
            if cfg['train'].get('save_optimizer', False):
                checkpoint.update({
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict() if scaler is not None else None,
                })
            torch.save(checkpoint, ckpt_path)
            log_fn(f'Saved {ckpt_path}')

            keep_last = cfg['train'].get('keep_last_checkpoints', 0)
            if keep_last > 0:
                ckpt_files = sorted(
                    f for f in os.listdir(work_dir)
                    if f.startswith('epoch_') and f.endswith('.pth'))
                for old_name in ckpt_files[:-keep_last]:
                    old_path = os.path.join(work_dir, old_name)
                    if old_path != args.resume:
                        try:
                            os.remove(old_path)
                            log_fn(f'Removed old checkpoint {old_path}')
                        except OSError as exc:
                            log_fn(f'Could not remove old checkpoint {old_path}: {exc}')

    log_fn('\nTraining complete!')
    log_file.close()


if __name__ == '__main__':
    main()
