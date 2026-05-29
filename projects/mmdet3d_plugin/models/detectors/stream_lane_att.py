"""
StreamLaneATT — Level 3 unified detector.

Architecture:
  Multi-view images
        |
        v
  Shared backbone (ResNet-50)
        |
        v
  FPN neck
        |
        v
  3D Position Encoder (PETR-style)
        |
        v                            obj_queries + lane_queries (+ propagated from memory)
  Multi-view image features --------+
                                    v
                            Shared Transformer Decoder
                                    |
        +---------------------------+---------------------------+
        v                                                       v
  Object Head                                             Lane Head
   (3D bboxes)                                          (3D anchor lines)

Loss = L_obj + lambda_lane * L_lane

Memory queue propagates BOTH obj and lane queries across frames
(motion-compensated via ego_pose).
"""
from typing import Optional, Dict, List
from contextlib import nullcontext

import torch
import torch.nn as nn
from torchvision.models import resnet50

from ..utils.lane_anchor_query import LaneAnchorQuery
from ..utils.petr_position_encoder import PETR3DPositionEncoder
from ..utils.memory_queue import MemoryQueue
from ..utils.streampetr_decoder import StreamPETRDecoder
from ..dense_heads.object_query_head import ObjectQueryHead
from ..dense_heads.lane_query_head import LaneQueryHead


class CPFPN(nn.Module):
    """Minimal CPFPN: takes ResNet (C3, C4) -> two FPN levels at 256 ch."""
    def __init__(self, in_channels=(1024, 2048), out_channels=256):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels[0], out_channels, 1),
            nn.Conv2d(in_channels[1], out_channels, 1),
        ])
        self.fpn_conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, c3, c4):
        p4 = self.lateral_convs[1](c4)
        p3 = self.lateral_convs[0](c3) + nn.functional.interpolate(
            p4, size=c3.shape[-2:], mode='nearest')
        p3 = self.fpn_conv(p3)
        return [p3, p4]


class ResNetBackbone(nn.Module):
    """Wraps torchvision ResNet to expose (c3, c4) outputs."""
    def __init__(self, depth: int = 50, pretrained: bool = True):
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet50(weights=weights)
        self.conv1, self.bn1, self.relu, self.maxpool = (
            net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        c3 = self.layer3(x)
        c4 = self.layer4(c3)
        return c3, c4


class StreamLaneATT(nn.Module):
    """
    Level 3 unified detector.

    Args:
        cfg (dict): see configs/level3_*.py for full schema.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.embed_dims = cfg.get('embed_dims', 256)
        self.num_classes = cfg.get('num_classes', 10)
        self.num_obj_queries = cfg.get('num_obj_queries', 644)
        self.num_lanes = cfg.get('num_lanes', 25)
        self.num_lane_points = cfg.get('num_lane_points', 200)
        self.pc_range = cfg.get('pc_range', [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0])

        # ---- Backbone + neck ---------------------------------------------
        self.backbone = ResNetBackbone(depth=50, pretrained=True)
        self.neck = CPFPN(in_channels=(1024, 2048), out_channels=self.embed_dims)

        # ---- 3D Position encoder -----------------------------------------
        self.position_encoder = PETR3DPositionEncoder(
            feat_channels=self.embed_dims,
            embed_dims=self.embed_dims,
            depth_num=cfg.get('depth_num', 64),
            depth_start=cfg.get('depth_start', 1.0),
            position_range=cfg.get('position_range',
                                   [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0]),
            LID=cfg.get('LID', True),
            with_fpe=cfg.get('with_fpe', True),
        )

        # ---- Queries -----------------------------------------------------
        # Object queries — fully learnable embeddings + reference points
        self.obj_query_embed = nn.Embedding(self.num_obj_queries, self.embed_dims)
        self.obj_ref_points = nn.Parameter(
            torch.rand(self.num_obj_queries, 3))   # in [0, 1] normalised
        self.obj_pos_encoder = nn.Sequential(
            nn.Linear(3, self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims),
        )

        # Lane queries — anchor-line based
        self.lane_query = LaneAnchorQuery(
            num_lanes=self.num_lanes,
            num_points=self.num_lane_points,
            embed_dims=self.embed_dims,
            pc_range=self.pc_range,
            init_strategy=cfg.get('lane_init_strategy', 'uniform'),
        )

        # ---- Decoder -----------------------------------------------------
        self.num_decoder_layers = cfg.get('num_decoder_layers', 6)
        self.decoder = StreamPETRDecoder(
            num_layers=self.num_decoder_layers,
            embed_dims=self.embed_dims,
            num_heads=cfg.get('num_heads', 8),
            ffn_channels=cfg.get('ffn_channels', 2048),
            dropout=cfg.get('dropout', 0.1),
            return_intermediate=True,
        )

        # ---- Heads -------------------------------------------------------
        self.obj_head = ObjectQueryHead(
            embed_dims=self.embed_dims,
            num_classes=self.num_classes,
            code_size=cfg.get('code_size', 10),
            num_decoder_layers=self.num_decoder_layers,
            pc_range=self.pc_range,
        )
        self.lane_head = LaneQueryHead(
            embed_dims=self.embed_dims,
            num_points=self.num_lane_points,
            num_decoder_layers=self.num_decoder_layers,
            pc_range=self.pc_range,
        )

        # ---- Memory queues -----------------------------------------------
        self.obj_memory = MemoryQueue(
            max_len=cfg.get('memory_len', 4),
            embed_dims=self.embed_dims,
            with_ego_pos=True,
        )
        self.lane_memory = MemoryQueue(
            max_len=cfg.get('memory_len', 4),
            embed_dims=self.embed_dims,
            with_ego_pos=True,
        )

        # ---- Loss weights ------------------------------------------------
        self.lane_loss_weight = cfg.get('lane_loss_weight', 1.0)
        self.obj_cls_weight = cfg.get('obj_cls_weight', 2.0)
        self.obj_reg_weight = cfg.get('obj_reg_weight', 0.25)
        self.lane_cls_weight = cfg.get('lane_cls_weight_internal', 1.0)
        self.lane_reg_weight = cfg.get('lane_reg_weight_internal', 1.0)

        # Track scene change for memory reset
        self.prev_scene_token = None

    # =============================================================== #
    #  Forward helpers
    # =============================================================== #

    def extract_feat(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            imgs: [B, N_cam, 3, H, W]
        Returns:
            feats: [B, N_cam, embed_dims, H', W']  FPN level-0 (stride 16)
        """
        B, N, C, H, W = imgs.shape
        x = imgs.reshape(B * N, C, H, W)
        c3, c4 = self.backbone(x)
        feats = self.neck(c3, c4)                                       # list of 2 levels
        feat0 = feats[0]                                                # stride 16
        _, fc, fh, fw = feat0.shape
        return feat0.view(B, N, fc, fh, fw)

    def _get_obj_queries(self, batch_size: int):
        """Returns (queries, ref_xyz_norm) for object queries."""
        ref = self.obj_ref_points.sigmoid()                             # [Q, 3] normalised
        pos_embed = self.obj_pos_encoder(ref)                           # [Q, D]
        queries = self.obj_query_embed.weight + pos_embed               # [Q, D]
        queries = queries.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        ref = ref.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        return queries, ref

    # =============================================================== #
    #  Main forward
    # =============================================================== #

    def forward(self,
                imgs: torch.Tensor,
                img_metas: dict,
                gt_bboxes_3d: Optional[List[torch.Tensor]] = None,
                gt_labels_3d: Optional[List[torch.Tensor]] = None,
                gt_lanes: Optional[List[torch.Tensor]] = None,
                ego_pose: Optional[torch.Tensor] = None,
                timestamp: Optional[torch.Tensor] = None,
                scene_token: Optional[List[str]] = None,
                mode: str = 'train') -> dict:
        """
        Args:
            imgs:         [B, N_cam, 3, H, W]
            img_metas:    dict with keys lidar2img, pad_h, pad_w
            gt_bboxes_3d: list[B] of [M_i, 9] (xyz + wlh + yaw + vxvy)
            gt_labels_3d: list[B] of [M_i]
            gt_lanes:     list[B] of [N_i, num_lane_points, 3] (may be None)
            ego_pose:     [B, 4, 4] current frame ego->global
            timestamp:    [B]
            scene_token:  list[B] of scene IDs (used to reset memory)
            mode:         'train' or 'test'

        Returns:
            If mode == 'train': dict of losses
            If mode == 'test':  dict of predictions (cls_scores, bbox_preds, lanes)
        """
        B = imgs.shape[0]
        device = imgs.device

        # Reset memory at scene boundaries
        if scene_token is not None:
            if self.prev_scene_token is None or self.prev_scene_token != scene_token[0]:
                self.obj_memory.reset(B, device)
                self.lane_memory.reset(B, device)
                self.prev_scene_token = scene_token[0]

        # 1. Backbone + neck -> 3D-aware features
        img_feats = self.extract_feat(imgs)                             # [B, N, D, H', W']
        img_feats_pe = self.position_encoder(img_feats, img_metas)      # [B, N, D, H', W']

        # 2. Flatten image features for cross-attention
        _, _, D, Hf, Wf = img_feats_pe.shape
        memory = img_feats_pe.reshape(B, -1, D, Hf, Wf).permute(0, 1, 3, 4, 2).reshape(
            B, -1, D).contiguous()                                      # [B, N*H*W, D]

        # 3. Build queries — current frame + propagated history
        obj_q, obj_ref = self._get_obj_queries(B)                       # [B, Q, D], [B, Q, 3]
        lane_pack = self.lane_query(B)
        lane_q = lane_pack['queries']                                   # [B, K, D]
        lane_anchor = lane_pack['anchor_xyz']                           # [B, K, P, 3]
        # For matching to memory, use centroid of each lane anchor as ref
        lane_ref = lane_anchor.mean(dim=2)                              # [B, K, 3]

        if ego_pose is not None:
            obj_history = self.obj_memory.propagate(ego_pose)
            lane_history = self.lane_memory.propagate(ego_pose)
            # Concatenate current + history queries
            obj_q_all = torch.cat([obj_q, obj_history['queries']], dim=1)
            lane_q_all = torch.cat([lane_q, lane_history['queries']], dim=1)
        else:
            obj_q_all = obj_q
            lane_q_all = lane_q

        all_queries = torch.cat([obj_q_all, lane_q_all], dim=1)          # [B, Q+K, D]

        # 4. Run shared decoder. Keep transformer/heads in fp32 under AMP:
        # fp16 attention can overflow on long image memory and poison losses.
        fp32_ctx = torch.amp.autocast('cuda', enabled=False) if all_queries.is_cuda else nullcontext()
        with fp32_ctx:
            decoded = self.decoder(
                all_queries.float(), memory.float())                     # [L, B, Q+K, D]

            # 5. Split obj / lane portions (only current-frame queries get heads)
            num_obj = obj_q.shape[1]
            num_lane = lane_q.shape[1]
            # The history portion came after the current ones — drop it for head computation
            obj_decoded = decoded[:, :, :num_obj, :]
            lane_decoded = decoded[:, :, obj_q_all.shape[1]:obj_q_all.shape[1] + num_lane, :]

            # 6. Heads
            obj_out = self.obj_head(obj_decoded, obj_ref.float())
            lane_out = self.lane_head(lane_decoded, lane_anchor.float())

        # 7. Update memory (use last decoder layer's features)
        if ego_pose is not None and timestamp is not None:
            with torch.no_grad():
                self.obj_memory.push(
                    obj_decoded[-1], obj_out['bbox_preds'][-1, :, :, :3],
                    ego_pose, timestamp)
                self.lane_memory.push(
                    lane_decoded[-1], lane_ref, ego_pose, timestamp)

        # 8. Train or test
        if mode == 'train':
            return self._compute_losses(
                obj_out, lane_out, gt_bboxes_3d, gt_labels_3d, gt_lanes)
        else:
            return {
                'obj_cls': obj_out['cls_scores'][-1],                    # [B, Q, num_classes]
                'obj_box': obj_out['bbox_preds'][-1],                    # [B, Q, 10]
                'lane_cls': lane_out['cls_scores'][-1],                  # [B, K, 1]
                'lane_pts': lane_out['pts_preds'][-1],                   # [B, K, P, 3]
                'lane_len': lane_out['len_preds'][-1],                   # [B, K, 1]
            }

    # =============================================================== #
    #  Loss computation
    # =============================================================== #

    def _compute_losses(self, obj_out, lane_out,
                        gt_bboxes_3d, gt_labels_3d, gt_lanes):
        losses = {}

        # ---- Object losses (deep supervision per layer) ----
        cls_scores = obj_out['cls_scores']                              # [L, B, Q, C]
        bbox_preds = obj_out['bbox_preds']                              # [L, B, Q, 10]
        L, B, Q, C = cls_scores.shape

        total_cls = 0.
        total_reg = 0.
        n_pos = 0
        for lvl in range(L):
            for b in range(B):
                gt_box = gt_bboxes_3d[b] if gt_bboxes_3d else None
                gt_lbl = gt_labels_3d[b] if gt_labels_3d else None
                if gt_box is None or len(gt_box) == 0:
                    # All-negative classification
                    target = cls_scores.new_zeros(Q, C)
                    total_cls += self._focal_loss(cls_scores[lvl, b], target)
                    continue

                gt_box = gt_box.to(cls_scores.device, cls_scores.dtype)
                gt_lbl = gt_lbl.to(cls_scores.device)

                # Greedy match: predicted xyz to GT xyz
                pred_xyz = bbox_preds[lvl, b, :, :3]                    # [Q, 3]
                gt_xyz = gt_box[:, :3]                                  # [M, 3]
                dist = torch.cdist(pred_xyz, gt_xyz)                    # [Q, M]
                match_q, match_g = self._greedy_match(dist)

                # Cls target
                target = cls_scores.new_zeros(Q, C)
                for q_idx, g_idx in zip(match_q, match_g):
                    if 0 <= gt_lbl[g_idx] < C:
                        target[q_idx, gt_lbl[g_idx]] = 1.0
                total_cls += self._focal_loss(cls_scores[lvl, b], target)

                if len(match_q) > 0:
                    matched_pred = bbox_preds[lvl, b, match_q]
                    matched_gt = gt_box[match_g]
                    code_size = min(matched_pred.shape[-1], matched_gt.shape[-1])
                    total_reg += nn.functional.l1_loss(
                        matched_pred[..., :code_size],
                        matched_gt[..., :code_size])
                    n_pos += len(match_q)

        losses['obj_cls_loss'] = self.obj_cls_weight * total_cls / max(L * B, 1)
        losses['obj_reg_loss'] = self.obj_reg_weight * total_reg / max(L, 1)
        losses['obj_n_pos'] = torch.tensor(float(n_pos))

        # ---- Lane losses ----
        if gt_lanes is not None and any(g is not None and g.numel() > 0 for g in gt_lanes):
            lane_losses = self.lane_head.loss(lane_out, gt_lanes)
            losses['lane_cls_loss'] = self.lane_loss_weight * self.lane_cls_weight * \
                                     lane_losses['lane_cls_loss']
            losses['lane_reg_loss'] = self.lane_loss_weight * self.lane_reg_weight * \
                                     lane_losses['lane_reg_loss']
            losses['lane_n_pos'] = lane_losses['lane_n_positives']

        # Total
        losses['total_loss'] = sum(
            v for k, v in losses.items()
            if k.endswith('_loss') and isinstance(v, torch.Tensor)
        )
        return losses

    @staticmethod
    def _focal_loss(logits, target, alpha=0.25, gamma=2.0):
        p = logits.sigmoid()
        ce = nn.functional.binary_cross_entropy_with_logits(
            logits, target, reduction='none')
        pt = torch.where(target == 1, p, 1 - p)
        alpha_t = torch.where(target == 1, torch.full_like(p, alpha), torch.full_like(p, 1 - alpha))
        loss = alpha_t * (1 - pt) ** gamma * ce
        return loss.mean()

    @staticmethod
    def _greedy_match(cost: torch.Tensor, max_match: int = 100):
        Q, M = cost.shape
        if Q == 0 or M == 0:
            return [], []
        cost_cpu = cost.detach().cpu()
        flat = cost_cpu.flatten()
        order = flat.argsort()
        used_q, used_m = set(), set()
        mq, mm = [], []
        for idx in order:
            q = (idx // M).item()
            m = (idx % M).item()
            if q in used_q or m in used_m:
                continue
            mq.append(q); mm.append(m)
            used_q.add(q); used_m.add(m)
            if len(mq) >= min(Q, M, max_match):
                break
        return mq, mm
