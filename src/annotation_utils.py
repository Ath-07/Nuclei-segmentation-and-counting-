"""Import and quality-check independently drawn COCO polygon or QuPath GeoJSON labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .dataset import decode_instance_mask


def coco_image_instances(annotation_json: str | Path, image_filename: str, height: int, width: int) -> np.ndarray:
    data = json.loads(Path(annotation_json).read_text(encoding="utf-8"))
    matches = [
        item
        for item in data.get("images", [])
        if Path(item.get("file_name", "")).name == Path(image_filename).name
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one COCO image entry matching {image_filename}, found {len(matches)}.")
    image_info = matches[0]
    if image_info.get("height") != height or image_info.get("width") != width:
        raise ValueError("COCO image dimensions differ from the source image.")
    labels = np.zeros((height, width), dtype=np.int32)
    annotations = [item for item in data.get("annotations", []) if item.get("image_id") == image_info["id"]]
    instance_id = 1
    for annotation in annotations:
        segmentation = annotation.get("segmentation")
        if isinstance(segmentation, dict):
            counts = segmentation.get("counts")
            if not isinstance(counts, list):
                raise ValueError(
                    "Compressed COCO RLE needs pycocotools; export polygon masks or install pycocotools."
                )
            flat = np.zeros(height * width, dtype=np.uint8)
            cursor, value = 0, 0
            for run in counts:
                end = cursor + int(run)
                if end > len(flat):
                    raise ValueError("COCO RLE exceeds the declared image dimensions.")
                if value:
                    flat[cursor:end] = 1
                cursor, value = end, 1 - value
            if cursor != len(flat):
                raise ValueError("COCO RLE does not cover the declared image dimensions.")
            object_mask = flat.reshape((width, height)).T.astype(bool)
        else:
            object_mask = np.zeros((height, width), dtype=np.uint8)
            polygons = segmentation or []
            if not polygons or any(len(polygon) < 6 or len(polygon) % 2 for polygon in polygons):
                raise ValueError(f"Malformed COCO polygon for annotation {annotation.get('id')}.")
            for polygon in polygons:
                points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2).round().astype(np.int32)
                cv2.fillPoly(object_mask, [points], 1)
            object_mask = object_mask.astype(bool)
        labels[object_mask] = instance_id
        instance_id += 1
    return labels


def qupath_geojson_instances(geojson_path: str | Path, height: int, width: int) -> np.ndarray:
    data = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
    features = data.get("features", [])
    if not isinstance(features, list):
        raise ValueError("QuPath GeoJSON must contain a features array.")
    labels = np.zeros((height, width), dtype=np.int32)
    for instance_id, feature in enumerate(features, start=1):
        geometry = feature.get("geometry", {})
        kind, coordinates = geometry.get("type"), geometry.get("coordinates", [])
        polygons: list[Any]
        if kind == "Polygon":
            polygons = [coordinates[0]] if coordinates else []
        elif kind == "MultiPolygon":
            polygons = [polygon[0] for polygon in coordinates if polygon]
        else:
            raise ValueError(f"Unsupported QuPath geometry type {kind!r}; use Polygon or MultiPolygon.")
        if not polygons:
            raise ValueError(f"Feature {feature.get('id', instance_id)} has no exterior polygon.")
        object_mask = np.zeros((height, width), dtype=np.uint8)
        for polygon in polygons:
            points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2).round().astype(np.int32)
            if len(points) < 3:
                raise ValueError(f"Feature {feature.get('id', instance_id)} has fewer than three vertices.")
            cv2.fillPoly(object_mask, [points], 1)
        labels[object_mask.astype(bool)] = instance_id
    return labels


def validate_annotation_pair(
    image: np.ndarray,
    published_mask: np.ndarray,
    independent_mask: np.ndarray,
    ambiguous_region: np.ndarray | None = None,
) -> dict[str, int | float]:
    published = decode_instance_mask(published_mask)
    independent = decode_instance_mask(independent_mask)
    if image.shape[:2] != published.shape or image.shape[:2] != independent.shape:
        raise ValueError("Image, published mask, and independent mask dimensions must match.")
    if ambiguous_region is not None:
        ambiguous_region = np.asarray(ambiguous_region, dtype=bool)
        if ambiguous_region.shape != image.shape[:2]:
            raise ValueError("Ambiguous-region mask and image dimensions must match.")
        published[ambiguous_region] = 0
        independent[ambiguous_region] = 0
        published = _compact_labels(published)
        independent = _compact_labels(independent)
    from .evaluation import instance_metrics

    metrics = instance_metrics(independent, published)
    metrics.update(
        {
            "published_object_count": int(published.max()),
            "independent_object_count": int(independent.max()),
            "published_union_area_pixels": int((published > 0).sum()),
            "independent_union_area_pixels": int((independent > 0).sum()),
        }
    )
    return metrics


def _compact_labels(labels: np.ndarray) -> np.ndarray:
    compact = np.zeros(labels.shape, dtype=np.int32)
    for new_id, old_id in enumerate((value for value in np.unique(labels) if value > 0), start=1):
        compact[labels == old_id] = new_id
    return compact
