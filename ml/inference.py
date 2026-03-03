"""
Batch inference, visualization, and evaluation.

Usage:
    source ml_env/bin/activate
    python3 -m ml.inference
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from ml.config import (
    CHECKPOINT_DIR, VIZ_DIR, GROUND_TRUTH_AREAS,
    X_MIN, X_MAX, Y_MIN, Y_MAX, PIXEL_AREA_CM2,
)
from ml.model import MiniUNet
from ml.data_pipeline import load_all_scans, generate_dataset


def load_model(checkpoint_path=None, device='cuda'):
    """Load trained model from checkpoint."""
    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, 'best_model.pth')

    model = MiniUNet(in_channels=3, out_channels=1)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"Loaded model from {checkpoint_path} (epoch {checkpoint.get('epoch', '?')}, "
          f"dice={checkpoint.get('val_dice', '?'):.4f})")
    return model


def run_inference(model, records, device='cuda'):
    """Run model on all records, return predictions and areas."""
    results = {1: [], 2: []}

    with torch.no_grad():
        for rec in tqdm(records, desc="Inference"):
            image = torch.from_numpy(rec['image']).unsqueeze(0).to(device)
            pred = model(image)
            pred_mask = (pred > 0.5).float().cpu().numpy()[0, 0]  # (H, W)
            pred_area = float(np.sum(pred_mask)) * PIXEL_AREA_CM2

            results[rec['run_id']].append({
                'timestamp': rec['timestamp'],
                'image': rec['image'],
                'gt_mask': rec['mask'][0],
                'pred_mask': pred_mask,
                'label_area': rec['area'],
                'pred_area': pred_area,
            })

    return results


def visualize_samples(results, n_samples=8):
    """Generate per-scan 3-panel visualizations for sample scans from each run."""
    os.makedirs(VIZ_DIR, exist_ok=True)
    extent = [X_MIN, X_MAX, Y_MIN, Y_MAX]

    for run_id, recs in results.items():
        # Pick evenly spaced samples
        indices = np.linspace(0, len(recs) - 1, n_samples, dtype=int)
        for i, idx in enumerate(indices):
            rec = recs[idx]
            fig, axes = plt.subplots(1, 3, figsize=(18, 4))

            # Panel 1: Input (occupancy)
            axes[0].imshow(rec['image'][0], cmap='gray', aspect='auto',
                           extent=extent, origin='upper')
            axes[0].set_title('Input (occupancy + intensity)')
            axes[0].set_xlabel('X (m)')
            axes[0].set_ylabel('Y (m)')

            # Panel 2: Trough-based label
            axes[1].imshow(rec['image'][0], cmap='gray', aspect='auto',
                           extent=extent, origin='upper')
            gt_overlay = np.ma.masked_where(rec['gt_mask'] < 0.5, rec['gt_mask'])
            axes[1].imshow(gt_overlay, cmap='Blues', alpha=0.6, aspect='auto',
                           extent=extent, origin='upper')
            axes[1].set_title(f'Baseline label ({rec["label_area"]:.2f} cm²)')
            axes[1].set_xlabel('X (m)')

            # Panel 3: Model prediction
            axes[2].imshow(rec['image'][0], cmap='gray', aspect='auto',
                           extent=extent, origin='upper')
            pred_overlay = np.ma.masked_where(rec['pred_mask'] < 0.5, rec['pred_mask'])
            axes[2].imshow(pred_overlay, cmap='Greens', alpha=0.6, aspect='auto',
                           extent=extent, origin='upper')
            axes[2].set_title(f'Model prediction ({rec["pred_area"]:.2f} cm²)')
            axes[2].set_xlabel('X (m)')

            plt.suptitle(f'Run {run_id} — Scan {idx} ({rec["timestamp"]})', fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(VIZ_DIR, f'run{run_id}_scan_{i:03d}.png'), dpi=120)
            plt.close()

    print(f"Sample visualizations saved to {VIZ_DIR}/")


def plot_area_timeseries(results):
    """Plot predicted vs trough area over time for both runs."""
    os.makedirs(VIZ_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    for ax_idx, run_id in enumerate([1, 2]):
        recs = results[run_id]
        label_areas = [r['label_area'] for r in recs]
        pred_areas = [r['pred_area'] for r in recs]
        gt = GROUND_TRUTH_AREAS[run_id]

        ax = axes[ax_idx]
        ax.plot(label_areas, alpha=0.3, label='Trough method', color='blue', linewidth=0.5)
        ax.plot(pred_areas, alpha=0.6, label='Model prediction', color='green', linewidth=0.5)
        ax.axhline(y=gt, color='red', linestyle='--', linewidth=1.5,
                    label=f'Ground truth ({gt:.2f} cm²)')
        ax.axhline(y=np.mean(pred_areas), color='green', linestyle=':',
                    label=f'Model avg ({np.mean(pred_areas):.2f} cm²)')
        ax.axhline(y=np.mean(label_areas), color='blue', linestyle=':',
                    label=f'Trough avg ({np.mean(label_areas):.2f} cm²)')

        ax.set_title(f'Run {run_id} — Cross-sectional Area Over Time')
        ax.set_ylabel('Area (cm²)')
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper right', fontsize=8)

    axes[1].set_xlabel('Scan index')
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, 'area_timeseries.png'), dpi=150)
    plt.close()
    print(f"Time series plot saved to {VIZ_DIR}/area_timeseries.png")


def print_summary(results):
    """Print summary statistics comparing model vs ground truth."""
    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"{'Metric':<35} {'Run 1':>12} {'Run 2':>12}")
    print("-" * 65)

    for run_id in [1, 2]:
        recs = results[run_id]
        pred = [r['pred_area'] for r in recs]
        trough = [r['label_area'] for r in recs]
        results[run_id] = recs  # keep reference

    r1_pred = [r['pred_area'] for r in results[1]]
    r2_pred = [r['pred_area'] for r in results[2]]
    r1_trough = [r['label_area'] for r in results[1]]
    r2_trough = [r['label_area'] for r in results[2]]

    gt1, gt2 = GROUND_TRUTH_AREAS[1], GROUND_TRUTH_AREAS[2]

    print(f"{'Ground truth avg (cm²)':<35} {gt1:>12.2f} {gt2:>12.2f}")
    print(f"{'Model avg (cm²)':<35} {np.mean(r1_pred):>12.2f} {np.mean(r2_pred):>12.2f}")
    print(f"{'Model std (cm²)':<35} {np.std(r1_pred):>12.2f} {np.std(r2_pred):>12.2f}")
    print(f"{'Model median (cm²)':<35} {np.median(r1_pred):>12.2f} {np.median(r2_pred):>12.2f}")
    print(f"{'Trough avg (cm²)':<35} {np.mean(r1_trough):>12.2f} {np.mean(r2_trough):>12.2f}")

    err1 = abs(np.mean(r1_pred) - gt1) / gt1 * 100
    err2 = abs(np.mean(r2_pred) - gt2) / gt2 * 100
    print(f"{'Model relative error (%)':<35} {err1:>12.1f} {err2:>12.1f}")

    terr1 = abs(np.mean(r1_trough) - gt1) / gt1 * 100
    terr2 = abs(np.mean(r2_trough) - gt2) / gt2 * 100
    print(f"{'Trough relative error (%)':<35} {terr1:>12.1f} {terr2:>12.1f}")
    print("=" * 65)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data
    print("Loading data...")
    all_scans = load_all_scans()
    records = generate_dataset(all_scans)
    del all_scans

    # Load model
    model = load_model(device=device)

    # Run inference on all records
    results = run_inference(model, records, device=device)

    # Visualize
    visualize_samples(results, n_samples=8)
    plot_area_timeseries(results)
    print_summary(results)


if __name__ == "__main__":
    main()
