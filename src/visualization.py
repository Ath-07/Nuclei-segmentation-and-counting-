"""Dataset, mask, prediction, and error-panel visualization helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def colorize_instances(labels: np.ndarray, seed: int = 19) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError("Expected a 2-D instance label image.")
    rng = np.random.default_rng(seed)
    colors = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for instance_id in np.unique(labels):
        if instance_id > 0:
            color = rng.integers(40, 256, size=3, dtype=np.uint8)
            colors[labels == instance_id] = color
    return colors


def overlay_instances(image_rgb: np.ndarray, labels: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    if image_rgb.shape[:2] != labels.shape:
        raise ValueError("Image and instance labels have different dimensions.")
    colors = colorize_instances(labels)
    present = labels > 0
    output = image_rgb.astype(np.float32).copy()
    output[present] = (1 - alpha) * output[present] + alpha * colors[present]
    return np.clip(output, 0, 255).astype(np.uint8)


def save_comparison_panel(
    image_rgb: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    output_path: str | Path,
    title: str = "",
    tissue_mask: np.ndarray | None = None,
    ambiguous_mask: np.ndarray | None = None,
) -> None:
    gt, pred = np.asarray(ground_truth), np.asarray(prediction)
    if gt.ndim == 3:
        gt_instance_count = int(
            gt.astype(bool).reshape(len(gt), int(np.prod(gt.shape[1:]))).any(axis=1).sum()
        )
        gt_labels = np.zeros(gt.shape[1:], dtype=np.int32)
        for instance_id, mask in enumerate(gt, start=1):
            gt_labels[np.logical_and(mask, gt_labels == 0)] = instance_id
        gt = gt_labels
    else:
        gt_instance_count = len(set(np.unique(gt)) - {0})
    if pred.ndim == 3:
        pred_instance_count = int(
            pred.astype(bool).reshape(len(pred), int(np.prod(pred.shape[1:]))).any(axis=1).sum()
        )
        pred_labels = np.zeros(pred.shape[1:], dtype=np.int32)
        for instance_id, mask in enumerate(pred, start=1):
            pred_labels[np.logical_and(mask, pred_labels == 0)] = instance_id
        pred = pred_labels
    else:
        pred_instance_count = len(set(np.unique(pred)) - {0})
    gt_union, pred_union = gt > 0, pred > 0
    error = np.zeros((*gt.shape, 3), dtype=np.uint8)
    error[np.logical_and(gt_union, pred_union)] = (40, 180, 40)
    error[np.logical_and(gt_union, ~pred_union)] = (230, 40, 40)
    error[np.logical_and(pred_union, ~gt_union)] = (40, 80, 230)
    if tissue_mask is not None and np.asarray(tissue_mask).shape != gt.shape:
        raise ValueError("Tissue mask and instance labels have different dimensions.")
    if ambiguous_mask is not None and np.asarray(ambiguous_mask).shape != gt.shape:
        raise ValueError("Ambiguous mask and instance labels have different dimensions.")
    panel_count = 4 + int(tissue_mask is not None) + int(ambiguous_mask is not None)
    fig, axes = plt.subplots(1, panel_count, figsize=(4.5 * panel_count, 5))
    axes[0].imshow(image_rgb)
    axes[0].set_title("Original")
    axes[1].imshow(overlay_instances(image_rgb, gt))
    axes[1].set_title(f"Ground truth ({gt_instance_count})")
    axes[2].imshow(overlay_instances(image_rgb, pred))
    axes[2].set_title(f"Prediction ({pred_instance_count})")
    axes[3].imshow(error)
    axes[3].set_title("Error: TP green / FN red / FP blue")
    if tissue_mask is not None:
        axes[4].imshow(tissue_mask, cmap="gray", vmin=0, vmax=1)
        axes[4].set_title("Estimated tissue mask")
    if ambiguous_mask is not None:
        axes[-1].imshow(ambiguous_mask, cmap="gray", vmin=0, vmax=1)
        axes[-1].set_title("Ignored ambiguous region")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
