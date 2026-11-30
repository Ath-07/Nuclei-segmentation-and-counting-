"""Run all available baselines on the fixed held-out test manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classical_baseline import WatershedConfig, segment_nuclei
from src.dataset import decode_instance_mask, load_ambiguous_region, validate_splits
from src.evaluation import count_metrics, instance_metrics
from src.inference import NucleiPredictor
from src.preprocessing import estimate_tissue_mask
from src.runtime import require_managed_gpu_runtime
from src.visualization import save_comparison_panel


def _failure_tags(
    image_rgb: np.ndarray,
    ground_truth: np.ndarray,
    predicted_count: int,
    ground_truth_count: int,
    tissue_area: int,
) -> list[str]:
    tags = []
    if predicted_count < ground_truth_count:
        tags.append("undercount")
    elif predicted_count > ground_truth_count:
        tags.append("overcount")
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    if float(np.percentile(gray, 95) - np.percentile(gray, 5)) < 45:
        tags.append("low_contrast_heuristic")
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    if hsv[:, :, 1].size:
        quadrant_means = []
        for y_slice, x_slice in [
            (slice(0, image_rgb.shape[0] // 2), slice(0, image_rgb.shape[1] // 2)),
            (slice(0, image_rgb.shape[0] // 2), slice(image_rgb.shape[1] // 2, None)),
            (slice(image_rgb.shape[0] // 2, None), slice(0, image_rgb.shape[1] // 2)),
            (slice(image_rgb.shape[0] // 2, None), slice(image_rgb.shape[1] // 2, None)),
        ]:
            quadrant = hsv[y_slice, x_slice, 1]
            if quadrant.size:
                quadrant_means.append(float(quadrant.mean()))
        if len(quadrant_means) > 1 and np.std(quadrant_means) > 25:
            tags.append("stain_variation_heuristic")
        possible_artifact_fraction = np.mean(
            (hsv[:, :, 2] > 248) & (hsv[:, :, 1] > 100)
        )
        if possible_artifact_fraction > 0.02:
            tags.append("possible_artifact_heuristic")
    density = ground_truth_count / max(tissue_area, 1) * 1_000_000
    if density >= 75:
        tags.append("dense_tissue_heuristic")
    # Adjacent GT labels indicate crowded/touching boundaries, not annotation errors.
    horizontal = (ground_truth[:, 1:] > 0) & (ground_truth[:, :-1] > 0) & (
        ground_truth[:, 1:] != ground_truth[:, :-1]
    )
    vertical = (ground_truth[1:, :] > 0) & (ground_truth[:-1, :] > 0) & (
        ground_truth[1:, :] != ground_truth[:-1, :]
    )
    if horizontal.any() or vertical.any():
        tags.append("touching_boundary_heuristic")
    return tags


def _aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    output = []
    for method, group in rows.groupby("method"):
        if group["status"].iloc[0] != "ok":
            output.append({"method": method, "status": group["status"].iloc[0]})
            continue
        count_error = group["predicted_count"] - group["ground_truth_count"]
        output.append(
            {
                "method": method,
                "status": "ok",
                "image_count": int(len(group)),
                "instance_iou_mean": float(group["instance_iou_mean"].mean()),
                "instance_dice_mean": float(group["instance_dice_mean"].mean()),
                "aji_plus_mean": float(group["aji_plus"].mean()),
                "panoptic_quality_mean": float(group["panoptic_quality"].mean()),
                "detection_precision_mean": float(group["detection_precision"].mean()),
                "detection_recall_mean": float(group["detection_recall"].mean()),
                "count_mae": float(count_error.abs().mean()),
                "count_rmse": float(np.sqrt(np.square(count_error).mean())),
                "count_bias": float(count_error.mean()),
                "area_percentage_mae_percentage_points": float(
                    (group["predicted_area_percentage"] - group["ground_truth_area_percentage"]).abs().mean()
                ),
            }
        )
    return pd.DataFrame(output)


def _compact_labels(labels: np.ndarray) -> np.ndarray:
    compact = np.zeros(labels.shape, dtype=np.int32)
    for new_id, old_id in enumerate((value for value in np.unique(labels) if value > 0), start=1):
        compact[labels == old_id] = new_id
    return compact


def evaluate(
    manifest_path: str | Path,
    splits_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    image_size: int = 1024,
    score_threshold: float = 0.5,
    tissue_saturation_threshold: int = 12,
    tissue_value_threshold: int = 235,
    sam_enabled: bool = False,
    sam_checkpoint: str | Path | None = None,
    sam_cache: str | Path = "results/sam_cache",
    sam_config: dict | None = None,
    classical_config: dict | None = None,
    nms_threshold: float = 0.5,
    max_detections: int = 300,
    min_prediction_area: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_managed_gpu_runtime("Held-out evaluation")
    manifest = pd.read_csv(manifest_path).set_index("image_id")
    splits = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    validate_splits(splits, manifest.reset_index())
    test_ids = splits["test"]
    if not test_ids:
        raise ValueError("The held-out test split is empty.")
    if not set(test_ids).issubset(manifest.index):
        raise ValueError("Test split references files missing from the manifest.")
    if Path(checkpoint_path).is_file():
        model_predictor = NucleiPredictor(
            checkpoint_path, image_size=image_size, score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            max_detections=max_detections,
            min_prediction_area=min_prediction_area,
        )
    else:
        raise FileNotFoundError(
            f"Fine-tuned checkpoint missing: {checkpoint_path}. Train before running final test evaluation."
        )
    classical_parameters = WatershedConfig(**(classical_config or {}))
    methods = ["Otsu+Watershed", "SAM ViT-B (zero-shot)", "Mask R-CNN"]
    sam = None
    sam_status = "not_run: disabled by configuration"
    if sam_enabled:
        if sam_checkpoint and Path(sam_checkpoint).is_file():
            from src.sam_baseline import SAMBaseline

            sam_parameters = {key: value for key, value in (sam_config or {}).items() if key != "enabled"}
            try:
                sam = SAMBaseline(sam_checkpoint, sam_cache, **sam_parameters)
                sam_status = "ok"
            except (ImportError, FileNotFoundError) as exc:
                sam_status = f"not_run: {exc}"
                print(f"SAM baseline unavailable: {exc}")
        else:
            sam_status = "not_run: SAM checkpoint unavailable"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_id in test_ids:
        row = manifest.loc[image_id]
        image_bgr = cv2.imread(row.image_path, cv2.IMREAD_COLOR)
        raw_mask = cv2.imread(row.mask_path, cv2.IMREAD_UNCHANGED)
        if image_bgr is None or raw_mask is None:
            raise FileNotFoundError(f"Unreadable held-out image/mask pair for {image_id}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        ground_truth = decode_instance_mask(raw_mask)
        if ground_truth.shape != image_rgb.shape[:2]:
            raise ValueError(f"Image and annotation dimensions differ for {image_id}.")
        ambiguous = load_ambiguous_region(row.get("ambiguous_mask_path"), image_rgb.shape[:2])
        if ambiguous is not None:
            ground_truth[ambiguous] = 0
            ground_truth = _compact_labels(ground_truth)
        tissue = estimate_tissue_mask(
            image_rgb, tissue_saturation_threshold, tissue_value_threshold
        )
        gt_count = int(ground_truth.max())
        gt_area_percentage = float(100 * int((ground_truth > 0).sum()) / int(tissue.sum()))
        predictions = {
            "Otsu+Watershed": segment_nuclei(image_rgb, classical_parameters),
            "Mask R-CNN": None,
        }
        if ambiguous is not None:
            predictions["Otsu+Watershed"][ambiguous] = 0
            predictions["Otsu+Watershed"] = _compact_labels(predictions["Otsu+Watershed"])
        if sam is not None:
            predictions["SAM ViT-B (zero-shot)"] = sam.predict(image_rgb, cache_key=str(image_id))
            if ambiguous is not None:
                predictions["SAM ViT-B (zero-shot)"][ambiguous] = 0
                predictions["SAM ViT-B (zero-shot)"] = _compact_labels(
                    predictions["SAM ViT-B (zero-shot)"]
                )
        else:
            predictions["SAM ViT-B (zero-shot)"] = None
        predictions["Mask R-CNN"] = model_predictor.predict(row.image_path)
        for method in methods:
            if method == "SAM ViT-B (zero-shot)" and sam is None:
                rows.append({"image_id": image_id, "method": method, "status": sam_status})
                continue
            if method == "Mask R-CNN":
                result = predictions[method]
                pred_masks = result["masks"]
                if ambiguous is not None and len(pred_masks):
                    pred_masks = np.logical_and(pred_masks, ~ambiguous[None, :, :])
                    pred_masks = pred_masks[pred_masks.flatten(1).any(1)]
                pred_labels = np.zeros(ground_truth.shape, dtype=np.int32)
                for index, mask in enumerate(pred_masks, start=1):
                    pred_labels[np.logical_and(mask, pred_labels == 0)] = index
            else:
                pred_labels = predictions[method]
                pred_masks = np.stack(
                    [pred_labels == label for label in np.unique(pred_labels) if label > 0]
                ) if pred_labels.max() else np.zeros((0, *pred_labels.shape), dtype=bool)
            pred_count = int(len(pred_masks)) if method == "Mask R-CNN" else int(pred_labels.max())
            metric_prediction = pred_masks if method == "Mask R-CNN" else pred_labels
            metrics = instance_metrics(metric_prediction, ground_truth)
            pred_union = np.any(pred_masks, axis=0) if method == "Mask R-CNN" and len(pred_masks) else pred_labels > 0
            pred_area_percentage = float(100 * int(pred_union.sum()) / int(tissue.sum()))
            record = {
                "image_id": image_id,
                "method": method,
                "status": "ok",
                "predicted_area_percentage": pred_area_percentage,
                "ground_truth_area_percentage": gt_area_percentage,
                "failure_tags": ";".join(
                    _failure_tags(image_rgb, ground_truth, pred_count, gt_count, int(tissue.sum()))
                ),
                **metrics,
                "predicted_count": pred_count,
                "ground_truth_count": gt_count,
                **count_metrics(pred_count, gt_count),
            }
            rows.append(record)
            save_comparison_panel(
                image_rgb,
                ground_truth,
                pred_masks if method == "Mask R-CNN" else pred_labels,
                output_dir / "panels" / method.replace(" ", "_") /
                Path(image_id).with_suffix(".png"),
                title=f"{method} | {image_id}",
                tissue_mask=tissue,
                ambiguous_mask=ambiguous,
            )
    per_image = pd.DataFrame(rows)
    per_image.to_csv(output_dir / "per_image_metrics.csv", index=False)
    aggregate = _aggregate(per_image)
    aggregate.to_csv(output_dir / "comparison.csv", index=False)
    successful_rows = per_image[per_image.status == "ok"]
    for method, subset in successful_rows.groupby("method"):
        subset = subset.copy()
        subset["absolute_count_error"] = (
            subset["predicted_count"] - subset["ground_truth_count"]
        ).abs()
        for label, selection in [
            ("success", subset.sort_values(["absolute_count_error", "instance_iou_mean"], ascending=[True, False]).head(5)),
            ("failure", subset.sort_values(["absolute_count_error", "instance_iou_mean"], ascending=[False, True]).head(5)),
        ]:
            for _, example in selection.iterrows():
                source = manifest.loc[example.image_id]
                image = cv2.cvtColor(cv2.imread(source.image_path), cv2.COLOR_BGR2RGB)
                gt = decode_instance_mask(cv2.imread(source.mask_path, cv2.IMREAD_UNCHANGED))
                example_ambiguous = load_ambiguous_region(
                    source.get("ambiguous_mask_path"), image.shape[:2]
                )
                if example_ambiguous is not None:
                    gt[example_ambiguous] = 0
                    gt = _compact_labels(gt)
                if method == "Mask R-CNN":
                    pred = model_predictor.predict(source.image_path)
                    pred_masks = pred["masks"]
                    for index, mask in enumerate(pred["masks"], start=1):
                        if example_ambiguous is not None:
                            mask = np.logical_and(mask, ~example_ambiguous)
                        pred_masks[index - 1] = mask
                    pred_masks = pred_masks[pred_masks.flatten(1).any(1)]
                    pred_labels = pred_masks
                elif method == "Otsu+Watershed":
                    pred_labels = segment_nuclei(image, classical_parameters)
                    if example_ambiguous is not None:
                        pred_labels[example_ambiguous] = 0
                        pred_labels = _compact_labels(pred_labels)
                else:
                    pred_labels = sam.predict(image, cache_key=str(example.image_id))
                    if example_ambiguous is not None:
                        pred_labels[example_ambiguous] = 0
                        pred_labels = _compact_labels(pred_labels)
                save_comparison_panel(
                    image,
                    gt,
                    pred_labels,
                    output_dir / "failure_analysis" / method.replace(" ", "_") /
                    Path(example.image_id).with_name(
                        f"{label}_{Path(example.image_id).name}"
                    ).with_suffix(".png"),
                    title=f"{label}: {method} | {example.image_id}",
                    tissue_mask=estimate_tissue_mask(image),
                    ambiguous_mask=example_ambiguous,
                )
    failure_rows = []
    for _, record in successful_rows.iterrows():
        tags = [tag for tag in str(record.get("failure_tags", "")).split(";") if tag]
        if not tags:
            continue
        for tag in tags:
            failure_rows.append(
                {
                    "method": record["method"],
                    "category": tag,
                    "count_absolute_error": record["count_absolute_error"],
                    "instance_iou_mean": record["instance_iou_mean"],
                    "instance_dice_mean": record["instance_dice_mean"],
                }
            )
    failure_impact = pd.DataFrame(
        failure_rows,
        columns=["method", "category", "count_absolute_error", "instance_iou_mean", "instance_dice_mean"],
    )
    if not failure_impact.empty:
        failure_impact = failure_impact.groupby(["method", "category"], as_index=False).mean(
            numeric_only=True
        )
    failure_impact.to_csv(output_dir / "failure_category_impact.csv", index=False)
    print(aggregate.to_string(index=False))
    return per_image, aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="results/manifest.csv")
    parser.add_argument("--splits", default="results/splits.json")
    parser.add_argument("--checkpoint", default="weights/best_maskrcnn.pth")
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    import yaml

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    evaluate(
        args.manifest,
        args.splits,
        args.checkpoint,
        args.output_dir,
        config["data"]["image_size"],
        config["model"]["score_threshold"],
        config["data"]["tissue_saturation_threshold"],
        config["data"]["tissue_value_threshold"],
        config["sam"]["enabled"],
        config["paths"]["sam_checkpoint"],
        config["paths"]["sam_cache"],
        config["sam"],
        config["classical"],
        config["model"]["nms_threshold"],
        config["model"]["max_detections"],
        config["model"]["min_prediction_area"],
    )


if __name__ == "__main__":
    main()
