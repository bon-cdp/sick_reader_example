"""
Data pipeline: CSV parsing, rasterization, baseline-profile label generation,
calibration against ground truth, and PyTorch Dataset with augmentation.

The label generation works by:
1. Building a belt baseline profile (minimum Y at each X bin across many scans)
2. For each scan, computing material as the region where Y > baseline
3. Calibrating the baseline offset so run averages match known ground truth areas
"""
import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter
import torch
from torch.utils.data import Dataset, DataLoader

from ml.config import (
    CSV_FILES, GROUND_TRUTH_AREAS, IMG_W, IMG_H,
    X_MIN, X_MAX, Y_MIN, Y_MAX,
    MOUNTING_BRACKET_THRESHOLD, INTENSITY_NORMALIZATION, AUG_GAUSSIAN_SIGMA,
    AUG_NOISE_SIGMA, AUG_INTENSITY_RANGE, AUG_MAX_V_SHIFT, AUG_MAX_H_SHIFT,
    TRAIN_SPLIT, BATCH_SIZE, PIXEL_AREA_CM2,
)
from ml.utils import mask_to_area_cm2


# --- Belt surface X range (where the flat belt is, excluding sidewalls) ---
BELT_X_MIN = -0.22
BELT_X_MAX = 0.10
BELT_Y_MIN = -0.90   # lowest belt point
BELT_Y_MAX = -0.80   # above this is not belt surface
N_BASELINE_BINS = 100


# ---------------------------------------------------------------------------
# CSV Parsing
# ---------------------------------------------------------------------------

def parse_csv(csv_path):
    """
    Parse a scanner CSV file and group points by timestamp.
    Returns: list of dicts with 'timestamp', 'X', 'Y', 'I' (numpy arrays).
    """
    print(f"  Loading {os.path.basename(csv_path)}...")
    df = pd.read_csv(csv_path)

    # Filter mounting bracket artifact
    mask = np.abs(df['X'].values) > MOUNTING_BRACKET_THRESHOLD
    df = df[mask]

    scans = []
    for ts, group in df.groupby('Timestamp', sort=True):
        scans.append({
            'timestamp': ts,
            'X': group['X'].values.astype(np.float32),
            'Y': group['Y'].values.astype(np.float32),
            'I': group['I'].values.astype(np.float32),
        })

    print(f"    -> {len(scans)} scans parsed")
    return scans


def load_all_scans():
    """Load and parse both runs. Returns dict {run_id: list_of_scans}."""
    all_scans = {}
    for run_id, csv_path in CSV_FILES.items():
        all_scans[run_id] = parse_csv(csv_path)
    return all_scans


# ---------------------------------------------------------------------------
# Belt baseline profile estimation
# ---------------------------------------------------------------------------

def build_belt_baseline(all_scans, n_sample=500):
    """
    Build a robust belt surface baseline from the MINIMUM Y values at each
    X position across many scans from ALL runs.

    The belt has a troughed/concave shape. Material sits above this baseline.
    Using the minimum Y across many scans approximates the empty belt profile,
    since even with material present, the edges of the belt are visible.

    Returns: (baseline_x, baseline_y) — numpy arrays of shape (N_BASELINE_BINS-1,)
    """
    x_edges = np.linspace(BELT_X_MIN, BELT_X_MAX, N_BASELINE_BINS)
    y_per_bin = [[] for _ in range(N_BASELINE_BINS - 1)]

    total_scans = 0
    for run_id, scans in all_scans.items():
        sample = scans[:n_sample]
        for scan in sample:
            X, Y = scan['X'], scan['Y']
            # Belt surface points only
            mask = (X > BELT_X_MIN) & (X < BELT_X_MAX) & (Y > BELT_Y_MIN) & (Y < BELT_Y_MAX)
            bX = X[mask]
            bY = Y[mask]
            for x, y in zip(bX, bY):
                bin_idx = np.searchsorted(x_edges, x) - 1
                if 0 <= bin_idx < N_BASELINE_BINS - 1:
                    y_per_bin[bin_idx].append(y)
            total_scans += 1

    baseline_x = []
    baseline_y = []
    for i in range(N_BASELINE_BINS - 1):
        if len(y_per_bin[i]) > 10:
            x_center = (x_edges[i] + x_edges[i + 1]) / 2
            # 2nd percentile = robust minimum (ignoring measurement noise)
            baseline_x.append(x_center)
            baseline_y.append(np.percentile(y_per_bin[i], 2))

    baseline_x = np.array(baseline_x, dtype=np.float32)
    baseline_y = np.array(baseline_y, dtype=np.float32)

    print(f"  Belt baseline: {len(baseline_x)} bins from {total_scans} scans")
    print(f"  Y range: [{baseline_y.min():.5f}, {baseline_y.max():.5f}] "
          f"(curvature: {(baseline_y.max() - baseline_y.min())*100:.2f} cm)")

    return baseline_x, baseline_y


def calibrate_baseline(baseline_x, baseline_y, all_scans, n_sample=200):
    """
    Adjust the baseline offset so that the average MASK-BASED area matches
    the known ground truth areas.

    Uses binary search on the Y-offset to find the value that makes the
    average mask area across both runs match the ground truth averages.

    Returns: calibrated baseline_y (shifted up by offset), and calibration info dict.
    """
    # Show raw areas first
    for run_id, scans in all_scans.items():
        areas = []
        for scan in scans[:n_sample]:
            area = _compute_raw_area(scan, baseline_x, baseline_y)
            areas.append(area)
        print(f"  Run {run_id} raw integration area: {np.mean(areas):.3f} cm² "
              f"(target: {GROUND_TRUTH_AREAS[run_id]:.2f} cm²)")

    # Binary search for the Y-offset that makes mask areas match ground truth
    # Target: weighted average of ground truth areas
    gt_avg = np.mean(list(GROUND_TRUTH_AREAS.values()))
    sample_scans = {rid: scans[:n_sample] for rid, scans in all_scans.items()}

    def avg_mask_area(y_offset):
        test_y = baseline_y + y_offset
        all_areas = []
        for run_id, scans in sample_scans.items():
            for scan in scans:
                _, area = generate_material_mask(scan, baseline_x, test_y)
                all_areas.append(area)
        return np.mean(all_areas)

    # Binary search between 0 and 5mm offset
    lo, hi = 0.0, 0.005
    for _ in range(15):
        mid = (lo + hi) / 2
        area = avg_mask_area(mid)
        if area > gt_avg:
            lo = mid
        else:
            hi = mid

    y_offset = (lo + hi) / 2
    calibrated_y = baseline_y + y_offset
    print(f"  Calibrated Y offset: +{y_offset*1000:.3f} mm")

    # Verify per-run
    for run_id, scans in sample_scans.items():
        areas = []
        for scan in scans:
            _, area = generate_material_mask(scan, baseline_x, calibrated_y)
            areas.append(area)
        print(f"  Run {run_id} mask avg: {np.mean(areas):.3f} cm² "
              f"(target: {GROUND_TRUTH_AREAS[run_id]:.2f} cm²)")

    return calibrated_y, {'y_offset': y_offset}


def _compute_raw_area(scan, baseline_x, baseline_y):
    """Compute cross-sectional area of material above the baseline for a single scan."""
    X, Y = scan['X'], scan['Y']
    mask = (X > BELT_X_MIN) & (X < BELT_X_MAX) & (Y > BELT_Y_MIN) & (Y < BELT_Y_MAX)
    bX = X[mask]
    bY = Y[mask]

    if len(bX) < 10:
        return 0.0

    idx = np.argsort(bX)
    bX = bX[idx]
    bY = bY[idx]

    # Interpolate baseline at each point's X position
    interp_base = np.interp(bX, baseline_x, baseline_y)
    delta = np.clip(bY - interp_base, 0, None)
    return float(np.trapezoid(delta, bX) * 10000)


# ---------------------------------------------------------------------------
# Label mask generation
# ---------------------------------------------------------------------------

def generate_material_mask(scan, baseline_x, baseline_y):
    """
    Generate a binary material mask by marking pixels where the scan surface
    is above the calibrated belt baseline.

    Returns: (mask_array, area_cm2)
        mask_array: numpy array (IMG_H, IMG_W) float32
        area_cm2: float
    """
    mask = np.zeros((IMG_H, IMG_W), dtype=np.float32)
    X, Y, I = scan['X'], scan['Y'], scan['I']

    # Sort by X for profile processing
    sort_idx = np.argsort(X)
    X_s = X[sort_idx]
    Y_s = Y[sort_idx]

    # Focus on belt surface region
    belt_mask = ((X_s > BELT_X_MIN) & (X_s < BELT_X_MAX) &
                 (Y_s > BELT_Y_MIN) & (Y_s < BELT_Y_MAX))
    bX = X_s[belt_mask]
    bY = Y_s[belt_mask]

    if len(bX) < 10:
        return mask, 0.0

    # Interpolate baseline
    interp_base = np.interp(bX, baseline_x, baseline_y)

    # For each X position with material (Y > baseline), fill the mask column
    # from the baseline to the scan surface
    for k in range(len(bX)):
        x, y_surface = bX[k], bY[k]
        y_base = interp_base[k]

        if y_surface <= y_base:
            continue

        # Map to pixel coordinates
        col = int((x - X_MIN) / (X_MAX - X_MIN) * (IMG_W - 1))
        col = np.clip(col, 0, IMG_W - 1)

        # Fill from baseline to surface (in pixel rows)
        row_surface = int((Y_MAX - y_surface) / (Y_MAX - Y_MIN) * (IMG_H - 1))
        row_base = int((Y_MAX - y_base) / (Y_MAX - Y_MIN) * (IMG_H - 1))
        row_top = np.clip(row_surface, 0, IMG_H - 1)
        row_bot = np.clip(row_base, 0, IMG_H - 1)

        if row_top <= row_bot:
            mask[row_top:row_bot + 1, col] = 1.0

    area = mask_to_area_cm2(mask)
    return mask, area


# ---------------------------------------------------------------------------
# Rasterization
# ---------------------------------------------------------------------------

def rasterize_scan(scan):
    """
    Convert a scan's (X, Y, I) point cloud to a 3-channel image.
    Channel 0: binary occupancy
    Channel 1: normalized intensity
    Channel 2: Gaussian-blurred occupancy (fills sparse gaps)

    Returns: numpy array (3, IMG_H, IMG_W) float32.
    """
    image = np.zeros((3, IMG_H, IMG_W), dtype=np.float32)
    X, Y, I = scan['X'], scan['Y'], scan['I']

    for k in range(len(X)):
        x, y, intensity = X[k], Y[k], I[k]
        if x < X_MIN or x > X_MAX or y < Y_MIN or y > Y_MAX:
            continue

        col = int((x - X_MIN) / (X_MAX - X_MIN) * (IMG_W - 1))
        row = int((Y_MAX - y) / (Y_MAX - Y_MIN) * (IMG_H - 1))
        col = np.clip(col, 0, IMG_W - 1)
        row = np.clip(row, 0, IMG_H - 1)

        image[0, row, col] = 1.0
        image[1, row, col] = max(image[1, row, col], intensity / INTENSITY_NORMALIZATION)

    # Channel 2: Gaussian blur of occupancy
    image[2] = gaussian_filter(image[0], sigma=AUG_GAUSSIAN_SIGMA)

    return image


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def generate_dataset(all_scans):
    """
    Process all scans from both runs:
    1. Build belt baseline from minimum Y across scans
    2. Calibrate baseline offset against ground truth areas
    3. Generate material masks and rasterize images

    Returns: list of dicts with keys:
        'image', 'mask', 'area', 'weight', 'run_id', 'timestamp'
    """
    print("=" * 60)
    print("BUILDING BELT BASELINE")
    print("=" * 60)
    baseline_x, baseline_y = build_belt_baseline(all_scans)

    print("\nCALIBRATING BASELINE")
    calibrated_y, cal_info = calibrate_baseline(baseline_x, baseline_y, all_scans)

    print("\n" + "=" * 60)
    print("GENERATING LABELS AND RASTERIZING")
    print("=" * 60)
    records = []

    for run_id, scans in all_scans.items():
        gt_area = GROUND_TRUTH_AREAS[run_id]
        print(f"\nRun {run_id} ({len(scans)} scans, target area: {gt_area:.2f} cm²)...")

        run_areas = []
        for i, scan in enumerate(scans):
            image = rasterize_scan(scan)
            material_mask, area = generate_material_mask(scan, baseline_x, calibrated_y)

            run_areas.append(area)
            records.append({
                'image': image,
                'mask': material_mask[np.newaxis, :, :],  # (1, H, W)
                'area': area,
                'run_id': run_id,
                'timestamp': scan['timestamp'],
            })

            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(scans)} scans processed "
                      f"(running avg area: {np.mean(run_areas):.3f} cm²)")

        avg_area = np.mean(run_areas)
        print(f"  Final avg area: {avg_area:.3f} cm² (target: {gt_area:.2f} cm²)")

        # Per-sample weights: higher for scans near the expected area
        for j, rec in enumerate(records[-len(scans):]):
            deviation = abs(rec['area'] - gt_area) / max(gt_area, 0.01)
            rec['weight'] = max(0.1, 1.0 - 0.5 * deviation)

    print(f"\nTotal records: {len(records)}")
    return records


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class ConveyorDataset(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        image = rec['image'].copy()
        mask = rec['mask'].copy()
        weight = rec['weight']
        run_id = rec['run_id']

        if self.augment:
            # Horizontal flip
            if np.random.random() > 0.5:
                image = image[:, :, ::-1].copy()
                mask = mask[:, :, ::-1].copy()

            # Gaussian noise on input
            noise = np.random.normal(0, AUG_NOISE_SIGMA, image.shape).astype(np.float32)
            image = np.clip(image + noise, 0, 1)

            # Intensity perturbation (channels 1 and 2)
            scale = np.random.uniform(*AUG_INTENSITY_RANGE)
            image[1] *= scale
            image[2] *= scale
            image = np.clip(image, 0, 1)

            # Vertical shift
            sv = np.random.randint(-AUG_MAX_V_SHIFT, AUG_MAX_V_SHIFT + 1)
            if sv != 0:
                image = np.roll(image, sv, axis=1)
                mask = np.roll(mask, sv, axis=1)
                if sv > 0:
                    image[:, :sv, :] = 0
                    mask[:, :sv, :] = 0
                else:
                    image[:, sv:, :] = 0
                    mask[:, sv:, :] = 0

            # Horizontal shift
            sh = np.random.randint(-AUG_MAX_H_SHIFT, AUG_MAX_H_SHIFT + 1)
            if sh != 0:
                image = np.roll(image, sh, axis=2)
                mask = np.roll(mask, sh, axis=2)
                if sh > 0:
                    image[:, :, :sh] = 0
                    mask[:, :, :sh] = 0
                else:
                    image[:, :, sh:] = 0
                    mask[:, :, sh:] = 0

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask),
            torch.tensor(weight, dtype=torch.float32),
            torch.tensor(run_id, dtype=torch.long),
        )


def create_dataloaders(records):
    """
    Split records into train/val (stratified by run) and create DataLoaders.
    """
    by_run = {}
    for rec in records:
        by_run.setdefault(rec['run_id'], []).append(rec)

    train_records = []
    val_records = []

    for run_id, recs in by_run.items():
        np.random.seed(42)
        indices = np.random.permutation(len(recs))
        split = int(len(recs) * TRAIN_SPLIT)
        for i in indices[:split]:
            train_records.append(recs[i])
        for i in indices[split:]:
            val_records.append(recs[i])

    print(f"Train: {len(train_records)}, Val: {len(val_records)}")

    train_ds = ConveyorDataset(train_records, augment=True)
    val_ds = ConveyorDataset(val_records, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)

    return train_loader, val_loader, train_ds, val_ds
