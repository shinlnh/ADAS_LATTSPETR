"""Visualise predicted lanes overlay on TuSimple test images — proof inference is real."""
import os
import json
import cv2
import numpy as np
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/eval_results/laneatt_tusimple/predictions.json')
    p.add_argument('--labels', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/datasets/tusimple/test_label.json')
    p.add_argument('--tusimple-root', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/datasets/tusimple')
    p.add_argument('--out-dir', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/eval_results/laneatt_tusimple/visualisations')
    p.add_argument('--n', type=int, default=8, help='Number of images to render')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.predictions) as f:
        preds = json.load(f)

    # Build GT lookup by raw_file
    gts = {}
    with open(args.labels) as f:
        for line in f:
            d = json.loads(line)
            gts[d['raw_file']] = d

    # Pick a spread of samples
    n = min(args.n, len(preds))
    indices = np.linspace(0, len(preds) - 1, n).astype(int)

    for idx in indices:
        pred = preds[idx]
        raw_file = pred['raw_file']
        if raw_file not in gts:
            continue

        img_path = os.path.join(args.tusimple_root, raw_file)
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        h_samples = gts[raw_file]['h_samples']
        gt_lanes = gts[raw_file]['lanes']
        pred_lanes = pred['lanes']

        # Draw GT in green
        for lane in gt_lanes:
            pts = [(x, y) for x, y in zip(lane, h_samples) if x >= 0]
            for i in range(len(pts) - 1):
                cv2.line(img, pts[i], pts[i+1], (0, 255, 0), 3)

        # Draw predictions in red
        for lane in pred_lanes:
            pts = [(x, y) for x, y in zip(lane, h_samples) if x >= 0]
            for i in range(len(pts) - 1):
                cv2.line(img, pts[i], pts[i+1], (0, 0, 255), 2)

        # Header text
        cv2.rectangle(img, (0, 0), (img.shape[1], 35), (0, 0, 0), -1)
        cv2.putText(img, f'GT (green) / Pred (red)  |  {raw_file.split("/")[-3]}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        out = os.path.join(args.out_dir, f'sample_{idx:04d}.jpg')
        cv2.imwrite(out, img)
        print(f'Saved {out}  ({len(gt_lanes)} GT, {len(pred_lanes)} pred lanes)')


if __name__ == '__main__':
    main()
