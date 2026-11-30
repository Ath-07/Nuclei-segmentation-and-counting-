"""Import one independent annotation, validate it, and save a review panel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.annotation_utils import coco_image_instances, qupath_geojson_instances, validate_annotation_pair
from src.dataset import decode_instance_mask, load_ambiguous_region
from src.visualization import save_comparison_panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Source image used for independent annotation")
    parser.add_argument("--published-mask", required=True, help="Matched published NuInsSeg mask")
    parser.add_argument("--annotation", required=True, help="CVAT COCO JSON or QuPath GeoJSON")
    parser.add_argument("--format", choices=("coco", "qupath"), required=True)
    parser.add_argument("--ambiguous-mask", help="Optional published ignore/ambiguous-region mask")
    parser.add_argument("--output-dir", default="annotations/independent/review")
    args = parser.parse_args()
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    published = cv2.imread(args.published_mask, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Cannot read source image: {args.image}")
    if published is None:
        raise FileNotFoundError(f"Cannot read published mask: {args.published_mask}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image_rgb.shape[:2]
    if args.format == "coco":
        independent = coco_image_instances(args.annotation, Path(args.image).name, height, width)
    else:
        independent = qupath_geojson_instances(args.annotation, height, width)
    ambiguous = load_ambiguous_region(args.ambiguous_mask, image_rgb.shape[:2])
    metrics = validate_annotation_pair(image_rgb, published, independent, ambiguous)
    published_labels = decode_instance_mask(published)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    basename = Path(args.image).stem
    labels_path = output / f"{basename}_independent.npz"
    np.savez_compressed(labels_path, instance_labels=independent)
    metrics_path = output / f"{basename}_comparison.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_comparison_panel(
        image_rgb,
        published_labels,
        independent,
        output / f"{basename}_annotation_review.png",
        title=f"Independent annotation review: {basename}",
        ambiguous_mask=ambiguous,
    )
    print(json.dumps({"labels": str(labels_path), "metrics": str(metrics_path), **metrics}, indent=2))


if __name__ == "__main__":
    main()
