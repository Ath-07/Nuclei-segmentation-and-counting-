"""Pixel-based nuclei and tissue measurements."""

from __future__ import annotations

import numpy as np

from .preprocessing import estimate_tissue_mask


def calculate_measurements(
    instance_masks: np.ndarray,
    image_rgb: np.ndarray,
    tissue_mask: np.ndarray | None = None,
    saturation_threshold: int = 12,
    value_threshold: int = 235,
) -> dict[str, int | float]:
    """Measure non-empty instances and union area without double-counting overlaps."""
    masks = np.asarray(instance_masks)
    if masks.size == 0 and masks.ndim == 1:
        masks = np.zeros((0, *image_rgb.shape[:2]), dtype=bool)
    if masks.ndim == 2:
        masks = masks[None, ...]
    if masks.ndim != 3:
        raise ValueError(f"Expected instance masks [N,H,W] or [H,W], received {masks.shape}")
    if masks.shape[1:] != image_rgb.shape[:2]:
        raise ValueError("Prediction masks and image must have matching spatial dimensions.")
    if tissue_mask is None:
        tissue_mask = estimate_tissue_mask(image_rgb, saturation_threshold, value_threshold)
    tissue_mask = np.asarray(tissue_mask, dtype=bool)
    if tissue_mask.shape != image_rgb.shape[:2]:
        raise ValueError("Tissue mask and image must have matching spatial dimensions.")
    valid_masks = masks.astype(bool, copy=False)
    count = int(sum(bool(mask.any()) for mask in valid_masks))
    union = np.any(valid_masks, axis=0) if len(valid_masks) else np.zeros(image_rgb.shape[:2], dtype=bool)
    union_area = int(union.sum())
    tissue_area = int(tissue_mask.sum())
    if tissue_area == 0:
        raise ValueError("Tissue area is zero; refusing to report density or area percentage.")
    return {
        "nuclei_count": count,
        "total_nuclei_area_pixels": union_area,
        "tissue_area_pixels": tissue_area,
        "nuclei_area_percentage": float(100.0 * union_area / tissue_area),
        "nuclei_density_per_million_tissue_pixels": float(count / tissue_area * 1_000_000.0),
    }


def labels_to_masks(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError("Instance labels must be a 2-D array.")
    ids = [value for value in np.unique(labels) if value > 0]
    if not ids:
        return np.zeros((0, *labels.shape), dtype=bool)
    return np.stack([labels == value for value in ids])
