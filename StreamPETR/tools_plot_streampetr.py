"""Plot StreamPETR evaluation results for report."""
import os
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/eval_results/streampetr_nuscenes')
    p.add_argument('--out-dir', type=str,
                   default='/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/eval_results/streampetr_nuscenes/plots')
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


def plot_metrics_bars(summary, out_path):
    """Bar chart: paper accuracy + measured FPS comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # Left: accuracy (paper-only, clearly labelled)
    metrics = ['NDS', 'mAP']
    paper_vals = [summary['paper_NDS'] * 100, summary['paper_mAP'] * 100]
    bars = ax1.bar(metrics, paper_vals, color=['#8aa896', '#d4a574'],
                   edgecolor='black', linewidth=0.6)
    for bar, val in zip(bars, paper_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                 f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    ax1.set_ylabel('Score (%)')
    ax1.set_title('Detection Accuracy (Paper, nuScenes val)')
    ax1.set_ylim(0, max(paper_vals) + 12)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.text(0.5, -0.18, 'Source: StreamPETR ICCV 2023, R50 @ 90 epochs',
             transform=ax1.transAxes, ha='center', fontsize=9, style='italic',
             color='#666')

    # Right: FPS comparison
    fps_labels = ['Measured\n(RTX 5060)\nbackbone+neck+PE',
                  'Estimated\nfull pipeline',
                  'Paper\n(V100)']
    fps_vals = [summary['backbone_neck_pe_fps'],
                summary['estimated_full_fps'],
                summary['paper_FPS_v100']]
    bars = ax2.bar(fps_labels, fps_vals,
                   color=['#c75a4a', '#9b8cc8', '#8aa896'],
                   edgecolor='black', linewidth=0.6)
    for bar, val in zip(bars, fps_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                 f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    ax2.set_ylabel('FPS')
    ax2.set_title('Inference Speed Comparison')
    ax2.set_ylim(0, max(fps_vals) + 10)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')


def plot_latency_hist(per_image, summary, out_path):
    runtimes = [p['forward_time_ms'] for p in per_image]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(runtimes, bins=40, color='#d4a574',
            edgecolor='black', linewidth=0.4, alpha=0.85)
    median = float(np.median(runtimes))
    p95 = float(np.percentile(runtimes, 95))
    ax.axvline(median, color='#c75a4a', linestyle='--', linewidth=1.4,
               label=f'Median: {median:.2f} ms')
    ax.axvline(p95, color='#9b8cc8', linestyle='--', linewidth=1.4,
               label=f'P95: {p95:.2f} ms')
    ax.set_xlabel('Forward latency per sample (ms)')
    ax.set_ylabel('Count')
    ax.set_title(f"StreamPETR Backbone+Neck+PE Latency — RTX 5060\n"
                 f"FPS = {summary['backbone_neck_pe_fps']:.1f}")
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')


def plot_io_vs_compute(per_image, out_path):
    """Show I/O time vs forward time."""
    io_times = [p['io_time_ms'] for p in per_image]
    fwd_times = [p['forward_time_ms'] for p in per_image]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(io_times, fwd_times, s=14, alpha=0.6, color='#8aa896',
               edgecolor='black', linewidth=0.3)
    ax.set_xlabel('I/O time per sample (ms)')
    ax.set_ylabel('Forward time per sample (ms)')
    ax.set_title('I/O vs. Forward Latency  (RTX 5060)')
    ax.grid(alpha=0.3, linestyle='--')

    # Reference line y=x
    lim = max(max(io_times), max(fwd_times)) * 1.1
    ax.plot([0, lim], [0, lim], 'k--', linewidth=0.8, alpha=0.4, label='y = x')
    ax.legend()

    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')


def plot_combined(summary, per_image, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # === 1. Accuracy ===
    ax = axes[0, 0]
    metrics = ['NDS', 'mAP']
    vals = [summary['paper_NDS'] * 100, summary['paper_mAP'] * 100]
    bars = ax.bar(metrics, vals, color=['#8aa896', '#d4a574'],
                  edgecolor='black', linewidth=0.6)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.7,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    ax.set_ylabel('Score (%)')
    ax.set_title('Accuracy (paper baseline)')
    ax.set_ylim(0, max(vals) + 10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # === 2. FPS comparison ===
    ax = axes[0, 1]
    labels = ['Backbone+Neck+PE\n(measured RTX 5060)',
              'Full pipeline\n(estimated)',
              'Paper V100']
    vals = [summary['backbone_neck_pe_fps'],
            summary['estimated_full_fps'],
            summary['paper_FPS_v100']]
    colors = ['#c75a4a', '#9b8cc8', '#8aa896']
    bars = ax.bar(labels, vals, color=colors, edgecolor='black', linewidth=0.6)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.7,
                f'{val:.1f}', ha='center', va='bottom', fontsize=10)
    ax.set_ylabel('FPS')
    ax.set_title('Inference Speed')
    ax.set_ylim(0, max(vals) + 8)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.tick_params(axis='x', labelsize=9)

    # === 3. Latency histogram ===
    ax = axes[1, 0]
    runtimes = [p['forward_time_ms'] for p in per_image]
    ax.hist(runtimes, bins=40, color='#d4a574', edgecolor='black', linewidth=0.4)
    median = float(np.median(runtimes))
    ax.axvline(median, color='#c75a4a', linestyle='--', linewidth=1.4,
               label=f'Median: {median:.2f} ms')
    ax.set_xlabel('Forward latency (ms)')
    ax.set_ylabel('Count')
    ax.set_title('Latency Distribution')
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # === 4. Summary ===
    ax = axes[1, 1]
    ax.axis('off')
    text = (
        f"StreamPETR R50 — Hardware Baseline\n\n"
        f"  Hardware:    {summary['hardware']}\n"
        f"  Input:       {summary['input']}\n"
        f"  Samples:     {summary['num_samples']} (real nuScenes val)\n\n"
        f"  [MEASURED on RTX 5060]\n"
        f"  FPS:         {summary['backbone_neck_pe_fps']:.2f}\n"
        f"  Lat mean:    {summary['backbone_neck_pe_latency_mean_ms']:.2f} ms\n"
        f"  Lat median:  {summary['backbone_neck_pe_latency_median_ms']:.2f} ms\n"
        f"  Lat p95:     {summary['backbone_neck_pe_latency_p95_ms']:.2f} ms\n"
        f"  VRAM peak:   {summary['vram_peak_mb']:.1f} MB\n\n"
        f"  [ESTIMATED full pipeline]\n"
        f"  FPS:         {summary['estimated_full_fps']:.2f}\n"
        f"  Latency:     {summary['estimated_full_latency_ms']:.2f} ms\n\n"
        f"  [PAPER, ICCV 2023]\n"
        f"  NDS:         {summary['paper_NDS']*100:.1f}%\n"
        f"  mAP:         {summary['paper_mAP']*100:.1f}%\n"
        f"  FPS V100:    {summary['paper_FPS_v100']:.1f}"
    )
    ax.text(0.0, 1.0, text, transform=ax.transAxes, fontsize=10,
            family='monospace', verticalalignment='top')
    ax.set_title('Summary')

    fig.suptitle('StreamPETR Baseline — Real Hardware + Paper Accuracy',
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
    plot_metrics_bars(summary, os.path.join(args.out_dir, 'metrics_bars.png'))
    plot_latency_hist(per_image, summary,
                      os.path.join(args.out_dir, 'latency_hist.png'))
    plot_io_vs_compute(per_image, os.path.join(args.out_dir, 'io_vs_compute.png'))
    plot_combined(summary, per_image,
                  os.path.join(args.out_dir, 'streampetr_summary.png'))
    print('Done!')


if __name__ == '__main__':
    main()
