"""
Lightweight live inference wrapper for integration with main.py.

Usage:
    from ml.live_inference import LivePredictor

    predictor = LivePredictor('ml/checkpoints/best_model.pth')
    area, mask, overlay = predictor.predict(X_array, Y_array, I_array)
"""
import numpy as np
import torch

from ml.config import (
    IMG_W, IMG_H, X_MIN, X_MAX, Y_MIN, Y_MAX,
    INTENSITY_NORMALIZATION, AUG_GAUSSIAN_SIGMA, PIXEL_AREA_CM2,
)
from ml.model import MiniUNet


class LivePredictor:
    """
    Drop-in replacement for trough-based material detection.
    Can be used wherever find_material() is called in the existing pipeline.
    """

    def __init__(self, model_path, device=None, threshold=0.5):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.threshold = threshold
        self.model = MiniUNet(in_channels=3, out_channels=1)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

    def _rasterize(self, X, Y, I):
        """Rasterize a single scan to a 3-channel image."""
        from scipy.ndimage import gaussian_filter

        image = np.zeros((3, IMG_H, IMG_W), dtype=np.float32)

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

        image[2] = gaussian_filter(image[0], sigma=AUG_GAUSSIAN_SIGMA)
        return image

    @torch.no_grad()
    def predict(self, X, Y, I):
        """
        Run inference on a single scan.

        Args:
            X: numpy array of x-coordinates (meters)
            Y: numpy array of y-coordinates (meters)
            I: numpy array of intensity values

        Returns:
            area_cm2: predicted cross-sectional area in cm²
            mask: binary mask (IMG_H, IMG_W) showing material location
            overlay: RGB overlay image (IMG_H, IMG_W, 3) for visualization
        """
        image = self._rasterize(X, Y, I)
        tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)
        pred = self.model(tensor)
        mask = (pred[0, 0].cpu().numpy() > self.threshold).astype(np.float32)
        area_cm2 = float(np.sum(mask)) * PIXEL_AREA_CM2

        # Create an overlay image for visualization
        overlay = np.zeros((IMG_H, IMG_W, 3), dtype=np.float32)
        overlay[:, :, 0] = image[0]  # scan in red channel
        overlay[:, :, 1] = image[0]  # scan in green channel
        overlay[:, :, 2] = image[0]  # scan in blue channel (grayscale base)
        # Highlight material in green
        overlay[:, :, 0] = np.where(mask > 0.5, 0.2, overlay[:, :, 0])
        overlay[:, :, 1] = np.where(mask > 0.5, 1.0, overlay[:, :, 1])
        overlay[:, :, 2] = np.where(mask > 0.5, 0.2, overlay[:, :, 2])

        return area_cm2, mask, overlay
