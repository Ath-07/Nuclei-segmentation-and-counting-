"""Image and mask utilities shared by training and inference."""

from __future__ import annotations

import cv2
import numpy as np


def estimate_tissue_mask(
    image_rgb: np.ndarray, saturation_threshold: int = 12, value_threshold: int = 235
) -> np.ndarray:
    """Return a reproducible tissue mask by excluding near-white, low-saturation slide.

    This conservative HSV heuristic is not a substitute for pathologist review;
    pale tissue can be excluded and staining/background artifacts can be included.
    """
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        raise ValueError("Expected an RGB image with three channels.")
    hsv = cv2.cvtColor(image_rgb[:, :, :3], cv2.COLOR_RGB2HSV)
    tissue = (hsv[:, :, 1] > saturation_threshold) | (hsv[:, :, 2] < value_threshold)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tissue = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    if not tissue.any():
        raise ValueError(
            "Tissue mask is empty. Adjust thresholds or inspect the image; no whole-image fallback is used."
        )
    return tissue.astype(bool)


def resize_image_mask(
    image_rgb: np.ndarray, instance_labels: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    if image_rgb.shape[:2] != instance_labels.shape[:2]:
        raise ValueError("Image and instance mask must have identical spatial dimensions.")
    if size <= 0:
        raise ValueError("size must be positive")
    image = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    labels = cv2.resize(instance_labels.astype(np.int32), (size, size), interpolation=cv2.INTER_NEAREST)
    return image, labels
