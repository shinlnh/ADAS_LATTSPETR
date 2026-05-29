"""
LaneATT inference + FPS benchmark on user's RTX 5060.

Loads pretrained ResNet-34 LaneATT (TuSimple checkpoint) and runs inference
on nuScenes CAM_FRONT images (which we already have downloaded).

This gives us:
  - Verification that LaneATT runs on RTX 5060
  - FPS measurement on this hardware
  - Sample lane predictions visualised (optional)

Note: This is NOT a metric evaluation (no GT lane labels for nuScenes images).
For F1/Accuracy metrics, see the LaneATT paper:
  - ResNet-34 TuSimple: 96.71% F1, 95.63% Acc
  - ResNet-34 CULane:   76.66% F1
"""
import os
import sys
import time
import glob
import argparse

import cv2
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.models.laneatt import LaneATT


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str,
                   default='experiments/laneatt_r34_tusimple/models/model_0100.pt')
    p.add_argument('--backbone', type=str, default='resnet34')
    p.add_argument('--images-dir', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/data/nuscenes/samples/CAM_FRONT')
    p.add_argument('--n-images', type=int, default=200,
                   help='Number of images for FPS benchmark.')
    p.add_argument('--n-warmup', type=int, default=10)
    p.add_argument('--save-vis', type=str, default=None,
                   help='If set, save visualised samples to this directory.')
    p.add_argument('--anchors-freq-path', type=str,
                   default='data/tusimple_anchors_freq.pt')
    p.add_argument('--topk-anchors', type=int, default=1000)
    return p.parse_args()


def load_model(args, device):
    """Build LaneATT and load checkpoint (TuSimple config)."""
    model = LaneATT(
        backbone=args.backbone,
        S=72,
        topk_anchors=args.topk_anchors,
        anchors_freq_path=args.anchors_freq_path,
        img_h=360,
        img_w=640,
    )

    print(f'Loading checkpoint: {args.checkpoint}')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('model', ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f'  Missing keys: {len(missing)} (first 3: {missing[:3]})')
    if unexpected:
        print(f'  Unexpected keys: {len(unexpected)} (first 3: {unexpected[:3]})')

    model = model.to(device).eval()
    return model


def preprocess(img_path: str, target_h=360, target_w=640):
    """Load and resize image to LaneATT input size."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    orig_h, orig_w = img.shape[:2]
    img_resized = cv2.resize(img, (target_w, target_h))
    tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    return tensor, orig_h, orig_w


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f'Device: {device} ({gpu_name})')
    print(f'PyTorch: {torch.__version__}')

    # Resolve paths relative to LaneATT root
    laneatt_root = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(args.checkpoint):
        args.checkpoint = os.path.join(laneatt_root, args.checkpoint)
    if not os.path.isabs(args.anchors_freq_path):
        args.anchors_freq_path = os.path.join(laneatt_root, args.anchors_freq_path)

    model = load_model(args, device)

    # Gather images
    img_paths = sorted(glob.glob(os.path.join(args.images_dir, '*.jpg')))[:args.n_images]
    if len(img_paths) == 0:
        print(f'ERROR: No .jpg files found in {args.images_dir}')
        return
    print(f'Found {len(img_paths)} images.')

    # Warmup
    print(f'Warmup ({args.n_warmup} iterations)...')
    with torch.no_grad():
        for i in range(args.n_warmup):
            res = preprocess(img_paths[i % len(img_paths)])
            if res is None:
                continue
            tensor, _, _ = res
            tensor = tensor.unsqueeze(0).to(device)
            _ = model(tensor, conf_threshold=0.5, nms_thres=50.0, nms_topk=4)
    torch.cuda.synchronize()

    # FPS benchmark
    print(f'Running FPS benchmark on {len(img_paths)} images...')
    n_lanes_per_image = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for path in img_paths:
            res = preprocess(path)
            if res is None:
                continue
            tensor, _, _ = res
            tensor = tensor.unsqueeze(0).to(device)
            output = model(tensor, conf_threshold=0.5, nms_thres=50.0, nms_topk=4)
            # output is list of (proposals, anchors, attn_matrix, anchor_inds)
            proposals = output[0][0]
            n_lanes_per_image.append(proposals.shape[0])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    fps = len(img_paths) / elapsed
    n_lanes_avg = np.mean(n_lanes_per_image) if n_lanes_per_image else 0

    # GPU memory
    mem_mb = torch.cuda.max_memory_allocated(device) / 1024 / 1024

    print()
    print('=' * 60)
    print('LaneATT Inference Benchmark — Results')
    print('=' * 60)
    print(f'  Hardware:        {gpu_name}')
    print(f'  Backbone:        {args.backbone}')
    print(f'  Input size:      640 x 360')
    print(f'  Images tested:   {len(img_paths)}')
    print(f'  Total time:      {elapsed:.2f} s')
    print(f'  FPS:             {fps:.2f}')
    print(f'  Latency:         {1000/fps:.2f} ms / frame')
    print(f'  GPU memory peak: {mem_mb:.1f} MB')
    print(f'  Avg lanes/image: {n_lanes_avg:.2f}')
    print()
    print('Paper baseline (V100 GPU, paper metrics):')
    print(f'  ResNet-34 TuSimple: 96.71% F1 @ 250 FPS')
    print(f'  ResNet-34 CULane:   76.66% F1 @ 171 FPS')
    print('=' * 60)


if __name__ == '__main__':
    main()
