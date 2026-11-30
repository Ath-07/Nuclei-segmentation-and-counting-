"""Optional zero-shot Segment Anything baseline with deterministic postprocessing/cache."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(intersection / union) if union else 0.0


def postprocess_sam_masks(
    proposals: list[dict[str, Any]],
    image_shape: tuple[int, int],
    min_area: int = 20,
    max_area_fraction: float = 0.20,
    duplicate_iou_threshold: float = 0.70,
) -> np.ndarray:
    if min_area < 1:
        raise ValueError("min_area must be positive.")
    if not 0 < max_area_fraction <= 1:
        raise ValueError("max_area_fraction must be in (0, 1].")
    if not 0 <= duplicate_iou_threshold <= 1:
        raise ValueError("duplicate_iou_threshold must be in [0, 1].")
    height, width = image_shape
    max_area = int(height * width * max_area_fraction)
    candidates = []
    for proposal in proposals:
        segmentation = np.asarray(proposal.get("segmentation"), dtype=bool)
        if segmentation.shape != image_shape:
            raise ValueError(f"SAM mask has shape {segmentation.shape}; expected {image_shape}")
        area = int(segmentation.sum())
        if area < min_area or area > max_area:
            continue
        score = float(proposal.get("predicted_iou", 0.0)) * float(
            proposal.get("stability_score", 1.0)
        )
        if not np.isfinite(score):
            raise ValueError("SAM proposal contains a non-finite quality score.")
        candidates.append((score, area, segmentation))
    candidates.sort(key=lambda item: (-item[0], -item[1]))
    kept: list[tuple[float, int, np.ndarray]] = []
    for candidate in candidates:
        if any(_mask_iou(candidate[2], existing[2]) >= duplicate_iou_threshold for existing in kept):
            continue
        kept.append(candidate)
    labels = np.zeros(image_shape, dtype=np.int32)
    for label, (_, _, segmentation) in enumerate(kept, start=1):
        labels[segmentation & (labels == 0)] = label
    return labels


class SAMBaseline:
    def __init__(
        self,
        checkpoint: str | Path,
        cache_dir: str | Path,
        points_per_side: int = 24,
        pred_iou_threshold: float = 0.80,
        stability_score_threshold: float = 0.85,
        min_mask_area: int = 20,
        max_mask_area_fraction: float = 0.20,
        duplicate_iou_threshold: float = 0.70,
        device: str | None = None,
    ) -> None:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"SAM ViT-B checkpoint not found at {checkpoint}. Download it from the official "
                "Segment Anything model release or disable the optional baseline."
            )
        try:
            from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
            import torch
        except ImportError as exc:
            raise ImportError(
                "SAM is optional. Install the official segment-anything package and its compatible "
                "PyTorch dependencies to run this baseline."
            ) from exc
        from .runtime import require_managed_gpu_runtime

        require_managed_gpu_runtime("SAM evaluation")
        self.device = device or "cuda"
        if not self.device.startswith("cuda"):
            raise ValueError("SAM experiments must use the managed runtime's CUDA GPU.")
        model = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
        model.to(device=self.device)
        self.generator = SamAutomaticMaskGenerator(
            model,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_threshold,
            stability_score_thresh=stability_score_threshold,
        )
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_area = min_mask_area
        self.max_area_fraction = max_mask_area_fraction
        self.duplicate_iou_threshold = duplicate_iou_threshold

    def predict(self, image_rgb: np.ndarray, cache_key: str | None = None) -> np.ndarray:
        if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("SAM expects a three-channel RGB image.")
        digest = hashlib.sha256()
        digest.update((cache_key or "").encode("utf-8"))
        digest.update(np.ascontiguousarray(image_rgb).tobytes())
        cache_path = self.cache_dir / f"{digest.hexdigest()}.npz"
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as data:
                cached = data["labels"].astype(np.int32)
            if cached.shape != image_rgb.shape[:2]:
                raise ValueError(f"Cached SAM prediction has an invalid shape: {cache_path}")
            return cached
        proposals = self.generator.generate(image_rgb)
        labels = postprocess_sam_masks(
            proposals,
            image_rgb.shape[:2],
            self.min_area,
            self.max_area_fraction,
            self.duplicate_iou_threshold,
        )
        np.savez_compressed(cache_path, labels=labels)
        return labels
