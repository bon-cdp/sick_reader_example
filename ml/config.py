"""
Central configuration for the conveyor belt material segmentation model.
"""
import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "scanner_1_data_2026_02_27_09-36-03")
ML_DIR = os.path.join(BASE_DIR, "ml")
CHECKPOINT_DIR = os.path.join(ML_DIR, "checkpoints")
VIZ_DIR = os.path.join(ML_DIR, "viz")

CSV_FILES = {
    1: os.path.join(DATA_DIR, "scanner_1_data_2026_02_27_09-39-12.csv"),  # Run 1 (earlier)
    2: os.path.join(DATA_DIR, "scanner_1_data_2026_02_27_09-42-43.csv"),  # Run 2 (later)
}

# --- Ground Truth Areas (cm²) ---
GROUND_TRUTH_AREAS = {
    1: 2.91,  # Run 1 average cross-sectional area
    2: 6.00,  # Run 2 average cross-sectional area
}

# --- Rasterization ---
# Tight bounds focused on the belt region for maximum resolution.
# Belt surface spans X ~ -0.22 to +0.10, Y ~ -0.87 to -0.83.
# Material sits 1-10mm above the belt surface.
IMG_W = 256
IMG_H = 128
X_MIN = -0.26   # meters (slightly wider than belt)
X_MAX = 0.14    # meters
Y_MIN = -0.88   # meters (just below belt surface)
Y_MAX = -0.80   # meters (above tallest expected material)

# Physical area per pixel
PIXEL_WIDTH_M = (X_MAX - X_MIN) / IMG_W    # ~0.00352 m
PIXEL_HEIGHT_M = (Y_MAX - Y_MIN) / IMG_H   # ~0.00563 m
PIXEL_AREA_CM2 = PIXEL_WIDTH_M * PIXEL_HEIGHT_M * 10000  # ~0.198 cm²

# --- Trough Method Parameters ---
MOUNTING_BRACKET_THRESHOLD = 0.002  # Filter points with |X| < this
CONVEYOR_GAP_THRESHOLD = 0.02      # Max gap between consecutive conveyor points
TROUGH_TRIM = 10                    # Points to trim from scan edges
TROUGH_SMOOTH_WINDOW = 15          # Savitzky-Golay window (must be odd)
TROUGH_POLYORDER = 2
LOCAL_MIN_COMPARE_WINDOW = 30
LOCAL_MIN_Y_TOLERANCE = 0.005
INTENSITY_NORMALIZATION = 800.0     # Divide raw intensity by this

# --- Training Hyperparameters ---
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
GRAD_CLIP_MAX_NORM = 1.0
COSINE_T0 = 10
COSINE_T_MULT = 2
BCE_WEIGHT = 0.5
DICE_WEIGHT = 0.5
TRAIN_SPLIT = 0.8

# --- Augmentation ---
AUG_NOISE_SIGMA = 0.02
AUG_INTENSITY_RANGE = (0.85, 1.15)
AUG_MAX_V_SHIFT = 2   # pixels
AUG_MAX_H_SHIFT = 4   # pixels
AUG_GAUSSIAN_SIGMA = 1.0  # For occupancy blur channel
