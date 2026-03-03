"""
Shared utility functions: area calculation, polygon rasterization, coordinate transforms.
"""
import numpy as np
from ml.config import (
    IMG_W, IMG_H, X_MIN, X_MAX, Y_MIN, Y_MAX, PIXEL_AREA_CM2
)


def world_to_pixel(x, y):
    """Convert world coordinates (meters) to pixel coordinates."""
    col = int((x - X_MIN) / (X_MAX - X_MIN) * (IMG_W - 1))
    row = int((Y_MAX - y) / (Y_MAX - Y_MIN) * (IMG_H - 1))  # flip Y
    col = np.clip(col, 0, IMG_W - 1)
    row = np.clip(row, 0, IMG_H - 1)
    return row, col


def pixel_to_world(row, col):
    """Convert pixel coordinates back to world coordinates (meters)."""
    x = X_MIN + col / (IMG_W - 1) * (X_MAX - X_MIN)
    y = Y_MAX - row / (IMG_H - 1) * (Y_MAX - Y_MIN)
    return x, y


def shoelace_area(points):
    """
    Compute polygon area using the shoelace formula.
    Points: list of (x, y) tuples in meters.
    Returns: area in cm².
    """
    n = len(points)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += (x1 * y2) - (y1 * x2)
    return abs(area) / 2.0 * 10000  # m² to cm²


def mask_to_area_cm2(mask):
    """
    Compute cross-sectional area from a binary mask.
    mask: 2D numpy array (H, W) with values 0 or 1.
    Returns: area in cm².
    """
    return float(np.sum(mask > 0.5)) * PIXEL_AREA_CM2


def polygon_to_mask(polygon_points, img_h=IMG_H, img_w=IMG_W):
    """
    Rasterize a polygon (in world coordinates) into a binary mask.
    polygon_points: list of (x, y) tuples in meters.
    Returns: binary mask (H, W) as float32.
    """
    mask = np.zeros((img_h, img_w), dtype=np.float32)
    if len(polygon_points) < 3:
        return mask

    # Convert polygon to pixel coordinates
    rows = []
    cols = []
    for x, y in polygon_points:
        r, c = world_to_pixel(x, y)
        rows.append(r)
        cols.append(c)

    rows = np.array(rows)
    cols = np.array(cols)

    # Scanline fill algorithm
    r_min = max(int(rows.min()), 0)
    r_max = min(int(rows.max()), img_h - 1)

    n = len(rows)
    for r in range(r_min, r_max + 1):
        crossings = []
        for i in range(n):
            j = (i + 1) % n
            r1, c1 = rows[i], cols[i]
            r2, c2 = rows[j], cols[j]

            if r1 == r2:
                continue
            if (r1 <= r < r2) or (r2 <= r < r1):
                # Compute x-intersection
                t = (r - r1) / (r2 - r1)
                c_cross = c1 + t * (c2 - c1)
                crossings.append(c_cross)

        crossings.sort()
        # Fill between pairs of crossings
        for k in range(0, len(crossings) - 1, 2):
            c_start = max(int(np.ceil(crossings[k])), 0)
            c_end = min(int(np.floor(crossings[k + 1])), img_w - 1)
            if c_start <= c_end:
                mask[r, c_start:c_end + 1] = 1.0

    return mask
