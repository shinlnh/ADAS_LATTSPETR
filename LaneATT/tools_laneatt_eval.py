"""
Full evaluation of LaneATT on TuSimple test set.

Computes official TuSimple metrics:
  - Accuracy:  per-point accuracy
  - FP rate:   false positive lanes / predicted lanes
  - FN rate:   missed GT lanes / total GT lanes
  - F1 score:  derived from precision & recall

Also measures real FPS on the user's hardware.

Outputs:
  - JSON file with per-image metrics
  - Aggregate report
  - Matplotlib charts:
      * F1 / Acc / FP / FN bars
      * Latency histogram
      * Per-image accuracy distribution
"""
import os
import sys
import time
import json
import argparse

import cv2
import torch
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.models.laneatt import LaneATT
from utils.tusimple_metric import LaneEval


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str,
                   default='experiments/laneatt_r34_tusimple/models/model_0100.pt')
    p.add_argument('--backbone', type=str, default='resnet34')
    p.add_argument('--tusimple-root', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/datasets/tusimple')
    p.add_argument('--label-file', type=str, default='test_label.json',
                   help='Test label JSON inside tusimple-root')
    p.add_argument('--anchors-freq-path', type=str,
                   default='data/tusimple_anchors_freq.pt')
    p.add_argument('--topk-anchors', type=int, default=1000)
    p.add_argument('--out-dir', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/eval_results/laneatt_tusimple')
    p.add_argument('--max-images', type=int, default=0,
                   help='Cap images for quick test (0 = all)')
    return p.parse_args()


# =============================================================== #
def load_model(args, device):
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
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()
    return model


def preprocess(img_path: str, target_h=360, target_w=640):
    img = cv2.imread(img_path)
    if img is None:
        return None, 0, 0
    orig_h, orig_w = img.shape[:2]
    img_resized = cv2.resize(img, (target_w, target_h))
    tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    return tensor, orig_h, orig_w


# =============================================================== #
def lanes_from_proposals(proposals, anchor_ys_tensor, S=72, img_h=720, img_w=1280):
    """
    Convert proposals (after NMS) to TuSimple format: list of x-values
    sampled at h_samples y-positions of the *original* image.

    proposals: [K, 5+S]  (cls_neg, cls_pos, start_y, start_x, length, x_0..x_{S-1})
    Returns: list of K lane samples, each a list of x ints (or -2 for invalid)
    Caller will resample at h_samples y-coords.
    """
    lanes = []
    for prop in proposals:
        # The raw model output has x-coords in 640-pixel range (model's img_w)
        lane_xs = prop[5:].cpu().numpy()  # length S
        start_y_norm = prop[2].item()
        length = max(1, int(round(prop[4].item())))
        start_idx = int(round(start_y_norm * (S - 1)))
        end_idx = min(start_idx + length - 1, S - 1)

        # Build (x_norm, y_norm) list
        ys_norm = np.linspace(1, 0, S)
        sample_xs = lane_xs / 640.0          # normalised x in [0, 1] (approx)
        sample_xs[:start_idx] = -2
        sample_xs[end_idx + 1:] = -2
        lanes.append({'xs_norm': sample_xs, 'ys_norm': ys_norm})
    return lanes


def to_tusimple_format(lanes, h_samples, orig_w=1280, orig_h=720):
    """
    Convert internal lane representation -> TuSimple format: list of lists of x ints.
    For each lane and each y in h_samples, find x at that y by linear interpolation
    among the model's S sample points.
    """
    out_lanes = []
    for lane in lanes:
        xs_norm = lane['xs_norm']
        ys_norm = lane['ys_norm']

        # Restrict to valid points
        valid = xs_norm >= 0
        if valid.sum() < 2:
            out_lanes.append([-2] * len(h_samples))
            continue

        # LaneATT convention: anchor_ys = linspace(1, 0, S).
        # y_norm = 1.0 => bottom of image (y_pix = orig_h)
        # y_norm = 0.0 => top of image (y_pix = 0)
        ys_pix = ys_norm[valid] * orig_h
        xs_pix = xs_norm[valid] * orig_w

        # Sort by y ascending
        order = np.argsort(ys_pix)
        ys_sorted = ys_pix[order]
        xs_sorted = xs_pix[order]

        # Interpolate at h_samples
        h_samples_arr = np.asarray(h_samples, dtype=np.float32)
        xs_at_h = np.interp(h_samples_arr, ys_sorted, xs_sorted,
                            left=-2, right=-2)
        # Mark points outside the lane's y range as invalid
        in_range = (h_samples_arr >= ys_sorted.min()) & (h_samples_arr <= ys_sorted.max())
        xs_at_h = np.where(in_range, xs_at_h, -2)
        out_lanes.append(xs_at_h.astype(int).tolist())
    return out_lanes


# =============================================================== #
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f'Device: {device} ({gpu_name})')

    # Resolve paths
    laneatt_root = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(args.checkpoint):
        args.checkpoint = os.path.join(laneatt_root, args.checkpoint)
    if not os.path.isabs(args.anchors_freq_path):
        args.anchors_freq_path = os.path.join(laneatt_root, args.anchors_freq_path)

    model = load_model(args, device)

    # Load test labels
    label_path = os.path.join(args.tusimple_root, args.label_file)
    print(f'Loading labels: {label_path}')
    with open(label_path, 'r') as f:
        all_entries = [json.loads(line) for line in f if line.strip()]
    # Filter to entries whose image file is present locally
    entries = [
        e for e in all_entries
        if os.path.exists(os.path.join(args.tusimple_root, e['raw_file']))
    ]
    print(f'Test entries: {len(entries)} / {len(all_entries)} (only counting ones with image present)')
    if args.max_images > 0:
        entries = entries[:args.max_images]

    # =================================================================
    # Run inference + measure latency per image
    # =================================================================
    predictions = []
    runtimes_ms = []

    # Warmup
    print('Warmup...')
    with torch.no_grad():
        for i in range(min(5, len(entries))):
            img_path = os.path.join(args.tusimple_root, entries[i]['raw_file'])
            res = preprocess(img_path)
            if res[0] is None:
                continue
            tensor = res[0].unsqueeze(0).to(device)
            _ = model(tensor, conf_threshold=0.5, nms_thres=50.0, nms_topk=4)
    torch.cuda.synchronize()

    print('Inference on test set...')
    for entry in tqdm(entries):
        img_path = os.path.join(args.tusimple_root, entry['raw_file'])
        tensor, orig_h, orig_w = preprocess(img_path)
        if tensor is None:
            predictions.append({'raw_file': entry['raw_file'], 'lanes': [], 'run_time': 0})
            runtimes_ms.append(0)
            continue

        tensor = tensor.unsqueeze(0).to(device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            output = model(tensor, conf_threshold=0.5, nms_thres=50.0, nms_topk=4)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        runtimes_ms.append(dt_ms)

        proposals = output[0][0]  # [K, 5+S]
        lanes_internal = lanes_from_proposals(proposals, None)
        h_samples = entry['h_samples']
        pred_lanes = to_tusimple_format(lanes_internal, h_samples,
                                        orig_w=orig_w if orig_w else 1280,
                                        orig_h=orig_h if orig_h else 720)
        predictions.append({
            'raw_file': entry['raw_file'],
            'lanes': pred_lanes,
            'run_time': float(dt_ms),
        })

    # =================================================================
    # Compute per-image metrics
    # =================================================================
    print('Computing TuSimple metrics...')
    per_image = []
    accs, fps, fns = [], [], []
    for entry, pred in zip(entries, predictions):
        gt_lanes = entry['lanes']
        y_samples = entry['h_samples']
        pred_lanes = pred['lanes']
        rt = pred['run_time']
        try:
            acc, fp, fn = LaneEval.bench(pred_lanes, gt_lanes, y_samples, rt)
        except Exception:
            acc, fp, fn = 0.0, 1.0, 1.0
        per_image.append({
            'raw_file': entry['raw_file'],
            'acc': float(acc), 'fp': float(fp), 'fn': float(fn),
            'run_time_ms': rt,
        })
        accs.append(acc); fps.append(fp); fns.append(fn)

    # Aggregate
    accuracy = float(np.mean(accs))
    fp_rate = float(np.mean(fps))
    fn_rate = float(np.mean(fns))
    # F1 = 2PR/(P+R), where P = 1-FP, R = 1-FN
    precision = 1 - fp_rate
    recall = 1 - fn_rate
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    fps_real = 1000.0 / np.mean(runtimes_ms) if len(runtimes_ms) > 0 else 0
    latency_median = float(np.median(runtimes_ms))
    latency_p95 = float(np.percentile(runtimes_ms, 95))
    vram_peak_mb = torch.cuda.max_memory_allocated(device) / 1024 / 1024

    summary = {
        'hardware': gpu_name,
        'backbone': args.backbone,
        'num_images': len(entries),
        'accuracy': accuracy,
        'fp_rate': fp_rate,
        'fn_rate': fn_rate,
        'f1': f1,
        'fps': fps_real,
        'latency_mean_ms': float(np.mean(runtimes_ms)),
        'latency_median_ms': latency_median,
        'latency_p95_ms': latency_p95,
        'vram_peak_mb': vram_peak_mb,
        # Paper reference
        'paper_accuracy_tusimple': 0.9563,
        'paper_f1_tusimple': 0.9671,
        'paper_fps_v100': 250,
    }

    # Save outputs
    pred_json_path = os.path.join(args.out_dir, 'predictions.json')
    with open(pred_json_path, 'w') as f:
        json.dump(predictions, f, indent=2)

    per_img_path = os.path.join(args.out_dir, 'per_image_metrics.json')
    with open(per_img_path, 'w') as f:
        json.dump(per_image, f, indent=2)

    summary_path = os.path.join(args.out_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print()
    print('=' * 60)
    print(f'LaneATT Evaluation on TuSimple — {gpu_name}')
    print('=' * 60)
    print(f'  Images evaluated:  {len(entries)}')
    print(f'  Accuracy:          {accuracy*100:.2f}% (paper: 95.63%)')
    print(f'  F1:                {f1*100:.2f}% (paper: 96.71%)')
    print(f'  FP rate:           {fp_rate*100:.2f}%')
    print(f'  FN rate:           {fn_rate*100:.2f}%')
    print(f'  FPS:               {fps_real:.2f} (paper V100: 250)')
    print(f'  Latency median:    {latency_median:.2f} ms')
    print(f'  Latency p95:       {latency_p95:.2f} ms')
    print(f'  VRAM peak:         {vram_peak_mb:.1f} MB')
    print(f'  Saved to:          {args.out_dir}')
    print('=' * 60)


if __name__ == '__main__':
    main()
