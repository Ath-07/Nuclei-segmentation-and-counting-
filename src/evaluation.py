"""Instance-aware segmentation, detection, count, and area-percentage metrics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def _as_masks(instances: np.ndarray) -> np.ndarray:
    array = np.asarray(instances)
    if array.ndim == 2:
        ids = [value for value in np.unique(array) if value > 0]
        return np.stack([array == value for value in ids]) if ids else np.zeros((0, *array.shape), bool)
    if array.ndim == 3:
        return array.astype(bool)
    raise ValueError(f"Expected labeled [H,W] or binary [N,H,W] instances; received {array.shape}")


def pairwise_iou(predicted: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    pred, gt = _as_masks(predicted), _as_masks(ground_truth)
    if pred.shape[1:] != gt.shape[1:]:
        raise ValueError("Prediction and ground-truth masks must have equal dimensions.")
    if not len(pred) or not len(gt):
        return np.zeros((len(pred), len(gt)), dtype=np.float64)

    def bounds(masks: np.ndarray) -> list[tuple[int, int, int, int] | None]:
        result = []
        for mask in masks:
            ys, xs = np.where(mask)
            result.append(
                (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
                if len(xs)
                else None
            )
        return result

    pred_bounds, gt_bounds = bounds(pred), bounds(gt)
    pred_area = pred.reshape(len(pred), -1).sum(axis=1)[:, None]
    gt_area = gt.reshape(len(gt), -1).sum(axis=1)[None, :]
    intersections = np.zeros((len(pred), len(gt)), dtype=np.int64)
    for pred_index, pred_box in enumerate(pred_bounds):
        if pred_box is None:
            continue
        py0, py1, px0, px1 = pred_box
        for gt_index, gt_box in enumerate(gt_bounds):
            if gt_box is None:
                continue
            gy0, gy1, gx0, gx1 = gt_box
            y0, y1, x0, x1 = max(py0, gy0), min(py1, gy1), max(px0, gx0), min(px1, gx1)
            if y0 < y1 and x0 < x1:
                intersections[pred_index, gt_index] = np.logical_and(
                    pred[pred_index, y0:y1, x0:x1], gt[gt_index, y0:y1, x0:x1]
                ).sum()
    union = pred_area + gt_area - intersections
    return np.divide(intersections, union, out=np.zeros_like(intersections, dtype=float), where=union > 0)


def match_instances(
    predicted: np.ndarray, ground_truth: np.ndarray, iou_threshold: float = 0.5
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Hungarian one-to-one assignment, retaining pairs meeting the IoU threshold."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    iou = pairwise_iou(predicted, ground_truth)
    if not iou.size:
        return [], list(range(iou.shape[0])), list(range(iou.shape[1]))
    valid = iou >= iou_threshold
    valid_match_bonus = min(iou.shape) + 1
    assignment_scores = iou + valid * valid_match_bonus
    rows, cols = linear_sum_assignment(-assignment_scores)
    matches = [(int(r), int(c), float(iou[r, c])) for r, c in zip(rows, cols) if iou[r, c] >= iou_threshold]
    matched_pred = {r for r, _, _ in matches}
    matched_gt = {c for _, c, _ in matches}
    return (
        matches,
        [i for i in range(iou.shape[0]) if i not in matched_pred],
        [i for i in range(iou.shape[1]) if i not in matched_gt],
    )


def instance_metrics(
    predicted: np.ndarray, ground_truth: np.ndarray, iou_threshold: float = 0.5
) -> dict[str, float | int]:
    pred, gt = _as_masks(predicted), _as_masks(ground_truth)
    matches, false_positives, false_negatives = match_instances(pred, gt, iou_threshold)
    tp, fp, fn = len(matches), len(false_positives), len(false_negatives)
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else 0.0)
    dice = [2 * iou / (1 + iou) for _, _, iou in matches]
    iou_sum = sum(iou for _, _, iou in matches)
    # AJI+: one-to-one matched intersections over the union of all matched and
    # unmatched instances; false positives/negatives increase the denominator.
    matched_intersections = 0
    matched_union = 0
    for p_idx, g_idx, _ in matches:
        intersection = int(np.logical_and(pred[p_idx], gt[g_idx]).sum())
        matched_intersections += intersection
        matched_union += int(np.logical_or(pred[p_idx], gt[g_idx]).sum())
    unmatched_area = sum(int(mask.sum()) for mask in pred[false_positives]) + sum(
        int(mask.sum()) for mask in gt[false_negatives]
    )
    aji = matched_intersections / (matched_union + unmatched_area) if matched_union + unmatched_area else 1.0
    pq_denominator = tp + 0.5 * fp + 0.5 * fn
    return {
        "instance_iou_mean": float(np.mean([iou for _, _, iou in matches])) if matches else 0.0,
        "instance_dice_mean": float(np.mean(dice)) if dice else 0.0,
        "aji_plus": float(aji),
        "panoptic_quality": float(iou_sum / pq_denominator) if pq_denominator else 1.0,
        "detection_precision": float(precision),
        "detection_recall": float(recall),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "ground_truth_count": len(gt),
        "predicted_count": len(pred),
    }


def count_metrics(predicted_count: int, ground_truth_count: int) -> dict[str, float]:
    error = float(predicted_count - ground_truth_count)
    return {"count_absolute_error": abs(error), "count_squared_error": error**2, "count_bias": error}
