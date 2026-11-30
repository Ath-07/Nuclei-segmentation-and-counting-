from pathlib import Path

import numpy as np
import pytest

from src.dataset import decode_instance_mask, discover_pairs, make_splits
from src.evaluation import instance_metrics, match_instances
from src.measurements import calculate_measurements, labels_to_masks


def test_decode_integer_instance_mask_preserves_objects():
    raw = np.zeros((12, 12), dtype=np.uint16)
    raw[1:4, 1:4] = 8
    raw[7:10, 7:10] = 42
    labels = decode_instance_mask(raw)
    assert labels.max() == 2
    assert len(np.unique(labels)) == 3
    assert np.count_nonzero(labels) == 18


def test_decode_binary_mask_splits_disconnected_regions():
    binary = np.zeros((10, 10), dtype=np.uint8)
    binary[1:3, 1:3] = 255
    binary[7:9, 7:9] = 255
    labels = decode_instance_mask(binary)
    assert labels.max() == 2


def test_measurements_count_instances_and_union_not_overlapping_sum():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:, :, 0] = 80
    tissue = np.ones((10, 10), dtype=bool)
    masks = np.zeros((2, 10, 10), dtype=bool)
    masks[0, 1:5, 1:5] = True
    masks[1, 3:7, 3:7] = True
    result = calculate_measurements(masks, image, tissue)
    assert result["nuclei_count"] == 2
    assert result["total_nuclei_area_pixels"] == 28
    assert result["tissue_area_pixels"] == 100
    assert result["nuclei_area_percentage"] == pytest.approx(28.0)
    assert result["nuclei_density_per_million_tissue_pixels"] == pytest.approx(20_000)


def test_empty_prediction_and_empty_ground_truth_are_well_defined():
    empty = np.zeros((0, 8, 8), dtype=bool)
    metrics = instance_metrics(empty, empty)
    assert metrics["predicted_count"] == 0
    assert metrics["ground_truth_count"] == 0
    assert metrics["detection_precision"] == 1
    assert metrics["detection_recall"] == 1
    assert match_instances(empty, empty) == ([], [], [])


def test_empty_measurement_prediction_accepts_empty_list():
    image = np.zeros((6, 6, 3), dtype=np.uint8)
    tissue = np.ones((6, 6), dtype=bool)
    result = calculate_measurements([], image, tissue)
    assert result["nuclei_count"] == 0
    assert result["total_nuclei_area_pixels"] == 0
    assert result["nuclei_density_per_million_tissue_pixels"] == 0


def test_empty_prediction_counts_every_ground_truth_as_false_negative():
    ground_truth = np.zeros((8, 8), dtype=np.int32)
    ground_truth[1:4, 1:4] = 1
    metrics = instance_metrics(np.zeros((0, 8, 8), dtype=bool), ground_truth)
    assert metrics["false_negatives"] == 1
    assert metrics["false_positives"] == 0
    assert metrics["detection_recall"] == 0


def test_hungarian_matching_is_one_to_one_and_counts_duplicate_prediction():
    ground_truth = np.zeros((2, 8, 8), dtype=bool)
    ground_truth[0, 1:3, 1:3] = True
    ground_truth[1, 5:7, 5:7] = True
    predicted = np.concatenate([ground_truth, ground_truth[:1]], axis=0)
    matches, false_positives, false_negatives = match_instances(predicted, ground_truth, 0.5)
    assert len(matches) == 2
    assert false_positives == [2]
    assert false_negatives == []
    metrics = instance_metrics(predicted, ground_truth)
    assert metrics['true_positives'] == 2
    assert metrics['false_positives'] == 1
    assert metrics['detection_precision'] == pytest.approx(2 / 3)


def test_hungarian_matching_maximizes_valid_pairs_before_iou_sum(monkeypatch):
    # P0 can match either GT; P1 can only pass threshold against GT0.
    iou = np.array([[0.99, 0.51], [0.51, 0.49]])
    import src.evaluation as evaluation

    monkeypatch.setattr(evaluation, "pairwise_iou", lambda predicted, ground_truth: iou)
    predicted = np.zeros((2, 1, 1), dtype=bool)
    ground_truth = np.zeros((2, 1, 1), dtype=bool)
    matches, false_positives, false_negatives = evaluation.match_instances(predicted, ground_truth, 0.5)
    assert {(predicted_id, target_id) for predicted_id, target_id, _ in matches} == {(0, 1), (1, 0)}
    assert false_positives == []
    assert false_negatives == []


def test_labels_to_masks_empty_shape():
    assert labels_to_masks(np.zeros((4, 5), dtype=np.int32)).shape == (0, 4, 5)


def test_group_splits_are_deterministic_and_specimen_disjoint():
    import pandas as pd

    manifest = pd.DataFrame(
        {
            "image_id": [f"image-{group}-{patch}" for group in range(6) for patch in range(2)],
            "group_id": [f"specimen-{group}" for group in range(6) for _ in range(2)],
        }
    )
    first = make_splits(manifest, seed=19)
    second = make_splits(manifest, seed=19)
    assert first == second
    group_by_image = dict(zip(manifest.image_id, manifest.group_id))
    groups = {name: {group_by_image[image_id] for image_id in ids} for name, ids in first.items()}
    assert not (groups["train"] & groups["validation"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["validation"] & groups["test"])


def test_nuinsseg_discovery_selects_tissue_images_and_label_masks(tmp_path):
    import cv2

    organ = tmp_path / "human bladder"
    image = np.full((16, 16, 3), 180, dtype=np.uint8)
    labels = np.zeros((16, 16), dtype=np.uint8)
    labels[2:5, 2:5] = 1
    labels[9:12, 9:12] = 2
    vague = np.zeros((16, 16), dtype=np.uint8)
    vague[0:2, 0:2] = 255
    image_path = organ / "tissue images" / "human_bladder_01.png"
    mask_path = organ / "label masks" / "human_bladder_01.png"
    vague_path = organ / "vague areas" / "mask binary" / "human_bladder_01.png"
    for path, data in [
        (image_path, image),
        (mask_path, labels),
        (vague_path, vague),
        (organ / "distance maps" / "human_bladder_01.png", labels),
        (organ / "mask binary" / "human_bladder_01.png", labels),
        (organ / "label masks modify" / "human_bladder_01.png", labels),
        (organ / "nuclei border" / "disk1" / "human_bladder_01.png", labels),
        (organ / "vague areas" / "overlay_save_path" / "human_bladder_01.png", image),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), data)

    manifest = discover_pairs(tmp_path)
    assert len(manifest) == 1
    row = manifest.iloc[0]
    assert Path(row.image_path) == image_path
    assert Path(row.mask_path) == mask_path
    assert Path(row.ambiguous_mask_path) == vague_path
    assert row.object_count == 2
    assert row.ambiguous_pixel_count == 4
    assert row.organ_metadata == "bladder"
    assert row.species_metadata == "human"


def test_nuinsseg_discovery_matches_image_and_masks_with_different_extensions(tmp_path):
    import cv2

    organ = tmp_path / "human bladder"
    image = np.full((16, 16, 3), 180, dtype=np.uint8)
    labels = np.zeros((16, 16), dtype=np.uint8)
    labels[3:7, 4:8] = 1
    vague = np.zeros((16, 16), dtype=np.uint8)
    paths = [
        (organ / "tissue images" / "human_bladder_01.png", image),
        (organ / "label masks" / "human_bladder_01.tif", labels),
        (organ / "vague areas" / "mask binary" / "human_bladder_01.tiff", vague),
    ]
    for path, data in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), data)

    manifest = discover_pairs(tmp_path)
    assert len(manifest) == 1
    row = manifest.iloc[0]
    assert Path(row.image_path).suffix == ".png"
    assert Path(row.mask_path).suffix == ".tif"
    assert Path(row.ambiguous_mask_path).suffix == ".tiff"
    assert row.object_count == 1
