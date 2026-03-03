"""
Training script for the conveyor belt material segmentation model.

Usage:
    source ml_env/bin/activate
    python3 -m ml.train
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm

from ml.config import (
    CHECKPOINT_DIR, GROUND_TRUTH_AREAS,
    LEARNING_RATE, WEIGHT_DECAY, EPOCHS, EARLY_STOPPING_PATIENCE,
    GRAD_CLIP_MAX_NORM, COSINE_T0, COSINE_T_MULT,
    BCE_WEIGHT, DICE_WEIGHT, PIXEL_AREA_CM2,
)
from ml.model import MiniUNet, count_parameters
from ml.data_pipeline import load_all_scans, generate_dataset, create_dataloaders


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

class CombinedLoss(nn.Module):
    """Weighted combination of BCE and Dice loss with per-sample weights."""

    def __init__(self, bce_weight=BCE_WEIGHT, dice_weight=DICE_WEIGHT):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCELoss(reduction='none')

    def dice_loss(self, pred, target, smooth=1.0):
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        intersection = (pred_flat * target_flat).sum(dim=1)
        dice = (2.0 * intersection + smooth) / (
            pred_flat.sum(dim=1) + target_flat.sum(dim=1) + smooth
        )
        return 1.0 - dice  # (B,)

    def forward(self, pred, target, weights):
        bce = self.bce(pred, target).mean(dim=[1, 2, 3])  # (B,)
        dice = self.dice_loss(pred, target)                # (B,)
        per_sample = self.bce_weight * bce + self.dice_weight * dice
        return (per_sample * weights).mean()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_dice(pred, target, threshold=0.5):
    """Compute Dice coefficient (batch-averaged)."""
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum(dim=[1, 2, 3])
    union = pred_bin.sum(dim=[1, 2, 3]) + target.sum(dim=[1, 2, 3])
    dice = (2.0 * intersection + 1e-8) / (union + 1e-8)
    return dice.mean().item()


def compute_iou(pred, target, threshold=0.5):
    """Compute IoU (batch-averaged)."""
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum(dim=[1, 2, 3])
    union = pred_bin.sum(dim=[1, 2, 3]) + target.sum(dim=[1, 2, 3]) - intersection
    iou = (intersection + 1e-8) / (union + 1e-8)
    return iou.mean().item()


def predicted_areas(pred, run_ids, threshold=0.5):
    """Compute predicted area per sample, grouped by run ID."""
    pred_bin = (pred > threshold).float()
    pixel_counts = pred_bin.sum(dim=[1, 2, 3])  # (B,)
    areas = pixel_counts * PIXEL_AREA_CM2

    result = {}
    for run_id in [1, 2]:
        mask = (run_ids == run_id)
        if mask.any():
            result[run_id] = areas[mask].cpu().numpy()
    return result


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Data
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    all_scans = load_all_scans()
    records = generate_dataset(all_scans)
    train_loader, val_loader, train_ds, val_ds = create_dataloaders(records)

    # Free scan memory
    del all_scans

    # Model
    print("=" * 60)
    print("MODEL")
    print("=" * 60)
    model = MiniUNet(in_channels=3, out_channels=1).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    # Optimizer & scheduler
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=COSINE_T0, T_mult=COSINE_T_MULT)
    criterion = CombinedLoss()

    # Training state
    best_val_dice = 0.0
    patience_counter = 0
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("=" * 60)
    print("TRAINING")
    print("=" * 60)

    for epoch in range(EPOCHS):
        t0 = time.time()

        # --- Train ---
        model.train()
        train_loss = 0.0
        train_dice = 0.0
        n_train = 0

        for images, masks, weights, run_ids in tqdm(
            train_loader, desc=f"Epoch {epoch+1:3d} [train]", leave=False
        ):
            images = images.to(device)
            masks = masks.to(device)
            weights = weights.to(device)

            pred = model(images)
            loss = criterion(pred, masks, weights)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_MAX_NORM)
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_dice += compute_dice(pred, masks) * images.size(0)
            n_train += images.size(0)

        scheduler.step()
        train_loss /= max(n_train, 1)
        train_dice /= max(n_train, 1)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_iou = 0.0
        n_val = 0
        val_areas = {1: [], 2: []}

        with torch.no_grad():
            for images, masks, weights, run_ids in tqdm(
                val_loader, desc=f"Epoch {epoch+1:3d} [val]  ", leave=False
            ):
                images = images.to(device)
                masks = masks.to(device)
                weights = weights.to(device)

                pred = model(images)
                loss = criterion(pred, masks, weights)

                val_loss += loss.item() * images.size(0)
                val_dice += compute_dice(pred, masks) * images.size(0)
                val_iou += compute_iou(pred, masks) * images.size(0)
                n_val += images.size(0)

                # Accumulate per-run areas
                batch_areas = predicted_areas(pred, run_ids)
                for rid in [1, 2]:
                    if rid in batch_areas:
                        val_areas[rid].extend(batch_areas[rid].tolist())

        val_loss /= max(n_val, 1)
        val_dice /= max(n_val, 1)
        val_iou /= max(n_val, 1)

        # Area summaries
        r1_avg = np.mean(val_areas[1]) if val_areas[1] else 0.0
        r2_avg = np.mean(val_areas[2]) if val_areas[2] else 0.0
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch+1:3d}/{EPOCHS} | "
            f"loss: {train_loss:.4f}/{val_loss:.4f} | "
            f"dice: {train_dice:.4f}/{val_dice:.4f} | "
            f"IoU: {val_iou:.4f} | "
            f"area R1: {r1_avg:.2f} (gt {GROUND_TRUTH_AREAS[1]}) "
            f"R2: {r2_avg:.2f} (gt {GROUND_TRUTH_AREAS[2]}) | "
            f"lr: {optimizer.param_groups[0]['lr']:.6f} | "
            f"{elapsed:.1f}s"
        )

        # Checkpointing
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_dice': val_dice,
            'val_areas': {1: r1_avg, 2: r2_avg},
        }, os.path.join(CHECKPOINT_DIR, 'last_model.pth'))

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_dice': val_dice,
                'val_areas': {1: r1_avg, 2: r2_avg},
            }, os.path.join(CHECKPOINT_DIR, 'best_model.pth'))
            print(f"  -> New best model saved (dice={val_dice:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"  Early stopping after {epoch+1} epochs (patience={EARLY_STOPPING_PATIENCE})")
                break

    print("=" * 60)
    print(f"Training complete. Best val Dice: {best_val_dice:.4f}")
    print(f"Best model saved to: {os.path.join(CHECKPOINT_DIR, 'best_model.pth')}")


if __name__ == "__main__":
    train()
