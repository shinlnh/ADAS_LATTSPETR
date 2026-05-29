"""
Plot LaneATT evaluation results for report.

Reads:
  eval_results/laneatt_tusimple/summary.json
  eval_results/laneatt_tusimple/per_image_metrics.json

Produces:
  1. Bar chart: Accuracy / F1 / FP / FN comparing measured vs. paper
  2. Histogram: per-image latency distribution
  3. Histogram: per-image accuracy distribution
  4. Combined summary figure
"""
import os
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/eval_results/laneatt_tusimple')
    p.add_argument('--out-dir', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/eval_results/laneatt_tusimple/plots')
    return p.parse_args()


def setup_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 110,
        'savefig.dpi': 160,
        'savefig.bbox': 'tight',
    })


def plot_metric_bars(summary, out_path):
    """Bar chart comparing measured vs paper baseline."""
    metrics = ['Accuracy', 'F1', 'FP Rate', 'FN Rate']
    measured = [
        summary['accuracy'] * 100,
        summary['f1'] * 100,
        summary['fp_rate'] * 100,
        summary['fn_rate'] * 100,
    ]
    paper = [
        summary.get('paper_accuracy_tusimple', 0.9563) * 100,
        summary.get('paper_f1_tusimple', 0.9671) * 100,
        None, None,  # paper FP/FN not standard reported
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(metrics))
    w = 0.36

    bars1 = ax.bar(x - w/2, measured, w,
                   label=f"Measured (RTX 5060)",
                   color='#c75a4a', edgecolor='black', linewidth=0.6)

    paper_x, paper_y = [], []
    for i, p in enumerate(paper):
        if p is not None:
            paper_x.append(x[i] + w/2)
            paper_y.append(p)
    ax.bar(paper_x, paper_y, w,
           label='Paper (V100)',
           color='#8aa896', edgecolor='black', linewidth=0.6)

    # Value labels
    for bar, val in zip(bars1, measured):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    for x_pos, val in zip(paper_x, paper_y):
        ax.text(x_pos, val + 0.5, f'{val:.2f}',
                ha='center', va='bottom', fontsize=9)

    ax.set_ylabel('Percentage (%)')
    ax.set_title(f"LaneATT-R34 on TuSimple — {summary['hardware']}")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, max(105, max(measured) + 8))
    ax.legend(loc='upper right', framealpha=1)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')


def plot_latency_hist(per_image, summary, out_path):
    runtimes = [p['run_time_ms'] for p in per_image if p['run_time_ms'] > 0]
    if not runtimes:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    counts, bins, patches = ax.hist(runtimes, bins=50, color='#d4a574',
                                     edgecolor='black', linewidth=0.4, alpha=0.85)

    median = np.median(runtimes)
    p95 = np.percentile(runtimes, 95)
    ax.axvline(median, color='#c75a4a', linestyle='--', linewidth=1.4,
               label=f'Median: {median:.2f} ms')
    ax.axvline(p95, color='#9b8cc8', linestyle='--', linewidth=1.4,
               label=f'P95: {p95:.2f} ms')

    ax.set_xlabel('Latency per image (ms)')
    ax.set_ylabel('Frequency')
    ax.set_title(f"Inference Latency Distribution — {summary['hardware']}\n"
                 f"FPS = {summary['fps']:.1f}")
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')


def plot_accuracy_hist(per_image, summary, out_path):
    accs = [p['acc'] for p in per_image]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(accs, bins=40, color='#8aa896',
            edgecolor='black', linewidth=0.4, alpha=0.85)
    ax.axvline(summary['accuracy'], color='#c75a4a', linestyle='--',
               linewidth=1.4, label=f"Mean: {summary['accuracy']*100:.2f}%")

    ax.set_xlabel('Per-image accuracy')
    ax.set_ylabel('Number of images')
    ax.set_title('Per-Image Accuracy Distribution on TuSimple Test')
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')


def plot_combined(summary, per_image, out_path):
    """One figure with all key info, ready for report."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # === 1. Metrics bars ===
    ax = axes[0, 0]
    metrics = ['Acc', 'F1', 'FP', 'FN']
    measured = [summary['accuracy']*100, summary['f1']*100,
                summary['fp_rate']*100, summary['fn_rate']*100]
    colors = ['#8aa896', '#d4a574', '#c75a4a', '#9b8cc8']
    bars = ax.bar(metrics, measured, color=colors, edgecolor='black', linewidth=0.6)
    for bar, val in zip(bars, measured):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=10)
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Detection Metrics')
    ax.set_ylim(0, max(105, max(measured) + 8))
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # === 2. Latency histogram ===
    ax = axes[0, 1]
    runtimes = [p['run_time_ms'] for p in per_image if p['run_time_ms'] > 0]
    ax.hist(runtimes, bins=40, color='#d4a574', edgecolor='black', linewidth=0.4)
    ax.axvline(np.median(runtimes), color='#c75a4a', linestyle='--', linewidth=1.4,
               label=f'Median: {np.median(runtimes):.2f} ms')
    ax.set_xlabel('Latency (ms)')
    ax.set_ylabel('Count')
    ax.set_title(f"Inference Latency — {summary['fps']:.1f} FPS")
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # === 3. Per-image accuracy histogram ===
    ax = axes[1, 0]
    accs = [p['acc'] for p in per_image]
    ax.hist(accs, bins=30, color='#8aa896', edgecolor='black', linewidth=0.4)
    ax.axvline(summary['accuracy'], color='#c75a4a', linestyle='--', linewidth=1.4,
               label=f"Mean: {summary['accuracy']*100:.2f}%")
    ax.set_xlabel('Per-image accuracy')
    ax.set_ylabel('Count')
    ax.set_title('Accuracy Distribution')
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # === 4. Summary text panel ===
    ax = axes[1, 1]
    ax.axis('off')
    text = (
        f"LaneATT — Hardware Baseline\n\n"
        f"  Hardware:    {summary['hardware']}\n"
        f"  Backbone:    {summary['backbone']}\n"
        f"  Dataset:     TuSimple test ({summary['num_images']} images)\n\n"
        f"  Accuracy:    {summary['accuracy']*100:.2f}%   (paper: 95.63%)\n"
        f"  F1:          {summary['f1']*100:.2f}%   (paper: 96.71%)\n"
        f"  FP rate:     {summary['fp_rate']*100:.2f}%\n"
        f"  FN rate:     {summary['fn_rate']*100:.2f}%\n\n"
        f"  FPS:         {summary['fps']:.1f}   (paper V100: 250)\n"
        f"  Mean lat:    {summary['latency_mean_ms']:.2f} ms\n"
        f"  Median lat:  {summary['latency_median_ms']:.2f} ms\n"
        f"  P95 lat:     {summary['latency_p95_ms']:.2f} ms\n"
        f"  VRAM peak:   {summary['vram_peak_mb']:.1f} MB"
    )
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=11,
            family='monospace', verticalalignment='top')
    ax.set_title('Summary')

    fig.suptitle('LaneATT Baseline — Real Measurement on User Hardware',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')


def main():
    args = parse_args()
    setup_style()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.results_dir, 'summary.json'), 'r') as f:
        summary = json.load(f)
    with open(os.path.join(args.results_dir, 'per_image_metrics.json'), 'r') as f:
        per_image = json.load(f)

    print('Plotting...')
    plot_metric_bars(summary, os.path.join(args.out_dir, 'metrics_bars.png'))
    plot_latency_hist(per_image, summary, os.path.join(args.out_dir, 'latency_hist.png'))
    plot_accuracy_hist(per_image, summary, os.path.join(args.out_dir, 'accuracy_hist.png'))
    plot_combined(summary, per_image, os.path.join(args.out_dir, 'laneatt_summary.png'))
    print('Done!')


if __name__ == '__main__':
    main()
