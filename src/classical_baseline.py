"""Hematoxylin-channel Otsu segmentation with marker-controlled watershed."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class WatershedConfig:
    min_instance_area: int = 20
    max_instance_area: int = 12000
    distance_peak_fraction: float = 0.35
    opening_kernel: int = 3
    closing_kernel: int = 5


def hematoxylin_channel(image_rgb: np.ndarray) -> np.ndarray:
    """Approximate hematoxylin optical density via a fixed H&E stain vector."""
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        raise ValueError("Expected an RGB image with three channels.")
    rgb = image_rgb[:, :, :3].astype(np.float32)
    optical_density = -np.log(np.clip((rgb + 1.0) / 256.0, 1e-6, 1.0))
    vector = np.asarray([0.65, 0.70, 0.29], dtype=np.float32)
    vector /= np.linalg.norm(vector)
    channel = np.sum(optical_density * vector, axis=2)
    return cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def segment_nuclei(image_rgb: np.ndarray, config: WatershedConfig | None = None) -> np.ndarray:
    config = config or WatershedConfig()
    if not 0 < config.distance_peak_fraction < 1:
        raise ValueError("distance_peak_fraction must be between zero and one")
    channel = hematoxylin_channel(image_rgb)
    otsu_threshold, _ = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Optical density is high where the dark hematoxylin stain absorbs light.
    binary = (channel >= otsu_threshold).astype(np.uint8)
    open_size, close_size = max(1, config.opening_kernel), max(1, config.closing_kernel)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)
    if not cleaned.any():
        return np.zeros(cleaned.shape, dtype=np.int32)
    distance = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    local_max = cv2.dilate(distance, np.ones((3, 3), dtype=np.uint8))
    peaks = (distance == local_max) & (distance >= config.distance_peak_fraction * distance.max())
    peak_count, seeds = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)
    if peak_count <= 1:
        _, seeds = cv2.connectedComponents(cleaned, connectivity=8)
    markers = seeds.astype(np.int32)
    markers[cleaned == 0] = 0
    watershed_image = cv2.cvtColor(image_rgb[:, :, :3], cv2.COLOR_RGB2BGR).copy()
    cv2.watershed(watershed_image, markers)
    labels = np.zeros(cleaned.shape, dtype=np.int32)
    next_id = 1
    for marker_id in np.unique(markers):
        if marker_id <= 0:
            continue
        region = (markers == marker_id) & (cleaned > 0)
        area = int(region.sum())
        if config.min_instance_area <= area <= config.max_instance_area:
            labels[region] = next_id
            next_id += 1
    return labels


def predict(image_rgb: np.ndarray, config: WatershedConfig | None = None) -> dict[str, object]:
    labels = segment_nuclei(image_rgb, config)
    return {"labels": labels, "count": int(labels.max())}
