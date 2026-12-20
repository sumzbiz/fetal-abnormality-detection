"""Class activation maps from the ONNX model's feature map and the linear head (NumPy, no torch).

For a GAP -> linear head, the score of class c is ``mean_xy(sum_k W[c, k] F_k(x, y)) + b[c]``, so
``sum_k W[c, k] F_k`` is the exact spatial map of the score. Grad-CAM gives the same map up to a
positive factor (its channel weights are ``W[c, k] / (h * w)``). ``scale_cam`` mirrors
pytorch-grad-cam's scaling step by step, which a test checks.
"""

from __future__ import annotations

import cv2
import numpy as np


def class_activation_map(features: np.ndarray, weights: np.ndarray, class_index: int) -> np.ndarray:
    """features (C, h, w), weights (K, C) -> raw map (h, w) for one class."""
    return np.tensordot(weights[class_index], features, axes=([0], [0])).astype(np.float32)


def _min_max(cam: np.ndarray) -> np.ndarray:
    cam = cam - cam.min()
    return cam / (1e-7 + cam.max())


def scale_cam(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """ReLU, min-max to [0, 1], resize to ``size`` = (width, height), then min-max again.

    The second min-max is what pytorch-grad-cam does when it combines target layers; bilinear
    upsampling rarely hits the exact extremes, so without it the maps differ by up to ~0.5 %.
    """
    cam = _min_max(np.maximum(cam, 0))
    return _min_max(cv2.resize(cam.astype(np.float32), size))


def _palette() -> np.ndarray:
    """256-entry RGB lookup: deep blue -> teal -> yellow -> orange-red."""
    stops = np.array(
        [
            [0.00, 20, 30, 110],
            [0.30, 0, 140, 170],
            [0.55, 70, 200, 120],
            [0.75, 250, 220, 60],
            [1.00, 235, 60, 40],
        ],
        dtype=np.float32,
    )
    x = np.linspace(0, 1, 256)
    return np.stack([np.interp(x, stops[:, 0], stops[:, i]) for i in (1, 2, 3)], axis=1).astype(
        np.uint8
    )


PALETTE = _palette()


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def display_map(
    raw: np.ndarray, size: int, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The map as it is shown on screen and in the report (size x size).

    Starts from ``scale_cam`` (the same map the metrics use), smooths away the creases left by
    bilinear upsampling of a 7 x 7 grid, and returns a soft-edged version of the scan-area mask so
    the colour fades out just inside the scan instead of ending in a hard line.
    """
    cam = scale_cam(raw, (size, size))
    cam = cv2.GaussianBlur(cam, (0, 0), size / 64)
    cam = cam / (1e-7 + cam.max())
    if mask is None:
        return cam, np.ones_like(cam)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), size / 128)
    return cam, np.clip((soft - 0.5) * 2, 0, 1)


def heatmap_rgba(
    cam01: np.ndarray,
    soft: np.ndarray | None = None,
    low: float = 0.1,
    high: float = 0.7,
    max_alpha: float = 0.9,
) -> np.ndarray:
    """Colour the [0, 1] map; it is transparent below ``low`` and fades in smoothly up to ``high``."""
    idx = np.clip(np.round(cam01 * 255), 0, 255).astype(np.uint8)
    rgb = PALETTE[idx]
    alpha = smoothstep(low, high, cam01) * max_alpha
    if soft is not None:
        alpha = alpha * soft
    return np.dstack([rgb, np.round(alpha * 255).astype(np.uint8)])


def overlay(
    gray: np.ndarray, cam01: np.ndarray, soft: np.ndarray | None = None, strength: float = 0.7
) -> np.ndarray:
    """Blend the heatmap onto a grey image (for reports and figures): uint8 RGB."""
    base = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    rgba = heatmap_rgba(cam01, soft).astype(np.float32)
    a = rgba[..., 3:4] / 255.0 * strength
    return np.clip(base * (1 - a) + rgba[..., :3] * a, 0, 255).astype(np.uint8)


def energy_inside(cam01: np.ndarray, mask: np.ndarray) -> float:
    """Share of the (non-negative) map's total that falls inside ``mask``."""
    total = float(cam01.sum())
    return float(cam01[mask].sum() / total) if total > 0 else float("nan")
