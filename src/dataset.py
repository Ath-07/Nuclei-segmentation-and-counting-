"""Dataset discovery, instance-mask decoding, transforms, and leakage-safe splits."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_TOKENS = ("mask", "masks", "label", "labels", "annotation", "annotations", "instance", "instances", "gt")
AUXILIARY_TOKENS = ("ambiguous", "uncertain", "ignore")
GROUP_PATTERN = re.compile(r"(?:patient|specimen|slide|case|block)[-_ ]?([A-Za-z0-9]+)", re.IGNORECASE)
ORGAN_ALIASES = {
    "cerebellum": ("cerebellum",),
    "cerebrum": ("cerebrum", "brain"),
    "colon": ("colon", "rectum"),
    "epiglottis": ("epiglottis",),
    "jejunum": ("jejunum",),
    "kidney": ("kidney",),
    "liver": ("liver",),
    "lung": ("lung",),
    "melanoma": ("melanoma",),
    "muscle": ("muscle",),
    "oesophagus": ("oesophagus", "esophagus"),
    "palatine tonsil": ("palatine_tonsil", "tonsil"),
    "pancreas": ("pancreas",),
    "peritoneum": ("peritoneum",),
    "placenta": ("placenta",),
    "salivary gland": ("salivary_gland",),
    "spleen": ("spleen",),
    "stomach cardia": ("stomach_cardia", "cardia"),
    "stomach pylorus": ("stomach_pylorus", "pylorus"),
    "testis": ("testis",),
    "tongue": ("tongue",),
    "umbilical cord": ("umbilical_cord",),
    "urinary bladder": ("urinary_bladder", "bladder"),
}


def _normalized_stem(path: Path) -> str:
    value = path.stem.lower()
    value = re.sub(r"[\s-]+", "_", value)
    tokens = sorted((*MASK_TOKENS, *AUXILIARY_TOKENS), key=len, reverse=True)
    changed = True
    while changed:
        changed = False
        for token in tokens:
            updated = re.sub(rf"^(?:{token})[-_]+", "", value)
            updated = re.sub(rf"[-_]+(?:{token})$", "", updated)
            if updated != value:
                value, changed = updated, True
    return value


def _is_mask_path(path: Path) -> bool:
    stem = path.stem.lower()
    directory_parts = [part.lower() for part in path.parts[:-1]]
    in_mask_directory = any(
        re.search(rf"(?:^|[_\s-]){token}(?:$|[_\s-])", part)
        for part in directory_parts
        for token in MASK_TOKENS
    )
    return in_mask_directory or any(
        re.search(rf"(?:^|[_-]){token}(?:$|[_-])", stem) for token in MASK_TOKENS
    )


def _has_path_token(path: Path, tokens: tuple[str, ...]) -> bool:
    parts = [part.lower() for part in path.parts]
    return any(
        re.search(rf"(?:^|[_\s-]){token}(?:$|[_\s-])", part)
        for part in parts
        for token in tokens
    )


def _normalized_directory_name(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_-]+", " ", value.strip().lower()))


def _find_same_stem_file(directory: Path, relative_path: str) -> tuple[Path | None, list[Path]]:
    """Find a same-relative-stem file, allowing paired image/mask extensions to differ."""
    relative = Path(relative_path)
    parent = directory / relative.parent
    if not parent.is_dir():
        return None, []
    exact = parent / relative.name
    if exact.is_file():
        return exact, [exact]
    matches = sorted(
        path
        for path in parent.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and path.stem.casefold() == relative.stem.casefold()
    )
    return (matches[0] if len(matches) == 1 else None), matches


def _discover_nuinsseg_pairs(root: Path, files: list[Path]) -> pd.DataFrame:
    """Pair NuInsSeg's source images and instance labels, excluding derived maps."""
    relative_parts = {path: path.relative_to(root).parts for path in files}
    tissue_dirs = {
        path.parents[0]
        for path in files
        if len(relative_parts[path]) >= 2
        and _normalized_directory_name(relative_parts[path][-2]) == "tissue images"
    }
    label_dirs = {
        path.parents[0]
        for path in files
        if len(relative_parts[path]) >= 2
        and _normalized_directory_name(relative_parts[path][-2]) == "label masks"
    }
    if not tissue_dirs and not label_dirs:
        raise ValueError("NuInsSeg directory structure was detected incompletely: no tissue images or label masks.")
    if not tissue_dirs or not label_dirs:
        raise ValueError(
            "NuInsSeg-style layout requires both 'tissue images' and 'label masks' folders. "
            f"Found {len(tissue_dirs)} image folders and {len(label_dirs)} instance-label folders."
        )
    image_dirs_by_organ = {directory.parent: directory for directory in tissue_dirs}
    label_dirs_by_organ = {directory.parent: directory for directory in label_dirs}
    issues: list[str] = []
    rows: list[dict[str, Any]] = []
    matched_label_paths: set[Path] = set()
    matched_ambiguous_paths: set[Path] = set()
    for organ_root in sorted(set(label_dirs_by_organ) - set(image_dirs_by_organ), key=str):
        issues.append(
            f"'label masks' folder has no matching 'tissue images' folder: "
            f"{label_dirs_by_organ[organ_root].relative_to(root)}"
        )
    image_paths = sorted(
        path
        for path in files
        if len(relative_parts[path]) >= 2
        and _normalized_directory_name(relative_parts[path][-2]) == "tissue images"
    )
    for organ_root, image_dir in sorted(image_dirs_by_organ.items(), key=lambda item: str(item[0])):
        label_dir = label_dirs_by_organ.get(organ_root)
        if label_dir is None:
            issues.append(f"No 'label masks' folder for image folder: {image_dir.relative_to(root)}")
            continue
        organ_images = [path for path in image_paths if path.parent == image_dir]
        vague_mask_dir = organ_root / "vague areas" / "mask binary"
        for image_path in organ_images:
            relative_image_path = image_path.relative_to(image_dir).as_posix()
            label_path, label_candidates = _find_same_stem_file(label_dir, relative_image_path)
            if label_path is None and label_candidates:
                options = ", ".join(path.relative_to(root).as_posix() for path in label_candidates)
                issues.append(
                    f"Ambiguous same-stem instance labels for {image_path.relative_to(root)}: {options}"
                )
                continue
            if label_path is None:
                expected_label = label_dir / relative_image_path
                issues.append(
                    f"No matching instance label (same basename, any supported image extension) "
                    f"under {expected_label.parent.relative_to(root)} "
                    f"for image: {image_path.relative_to(root)}"
                )
                continue
            image_array = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            raw_mask = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
            if image_array is None:
                issues.append(f"Unreadable tissue image: {image_path.relative_to(root)}")
                continue
            if raw_mask is None:
                issues.append(f"Unreadable instance annotation: {label_path.relative_to(root)}")
                continue
            if image_array.shape[:2] != raw_mask.shape[:2]:
                issues.append(
                    f"Image/label dimensions differ: {image_path.relative_to(root)} "
                    f"{image_array.shape[:2]} vs {label_path.relative_to(root)} {raw_mask.shape[:2]}"
                )
                continue
            ambiguous_path, ambiguous_candidates = _find_same_stem_file(
                vague_mask_dir, relative_image_path
            )
            if ambiguous_path is None and ambiguous_candidates:
                options = ", ".join(path.relative_to(root).as_posix() for path in ambiguous_candidates)
                issues.append(
                    f"Ambiguous same-stem vague-area masks for {image_path.relative_to(root)}: {options}"
                )
                continue
            ambiguous_pixel_count = None
            if vague_mask_dir.is_dir() and ambiguous_path is None:
                issues.append(
                    f"Vague-area folder exists but has no matching mask for: {image_path.relative_to(root)}"
                )
                continue
            if ambiguous_path is not None:
                ambiguous = cv2.imread(str(ambiguous_path), cv2.IMREAD_UNCHANGED)
                if ambiguous is None:
                    issues.append(f"Unreadable vague-area mask: {ambiguous_path.relative_to(root)}")
                    continue
                if ambiguous.shape[:2] != image_array.shape[:2]:
                    issues.append(
                        f"Vague-area dimensions differ: {ambiguous_path.relative_to(root)}"
                    )
                    continue
                ambiguous_pixel_count = (
                    int(np.any(ambiguous != 0, axis=2).sum())
                    if ambiguous.ndim == 3
                    else int(np.count_nonzero(ambiguous))
                )
                matched_ambiguous_paths.add(ambiguous_path)
            try:
                labels = decode_instance_mask(raw_mask)
            except ValueError as exc:
                issues.append(f"Malformed instance annotation {label_path.relative_to(root)}: {exc}")
                continue
            matched_label_paths.add(label_path)
            relative_organ = organ_root.relative_to(root)
            organ_folder = relative_organ.parts[-1] if relative_organ.parts else organ_root.name
            species_match = re.match(r"^(human|mouse)\b", organ_folder.lower())
            organ_name = re.sub(r"^(?:human|mouse)\s*", "", organ_folder, flags=re.IGNORECASE)
            group_match = GROUP_PATTERN.search(image_path.relative_to(root).as_posix())
            rows.append(
                {
                    "image_path": str(image_path),
                    "mask_path": str(label_path),
                    "image_id": image_path.relative_to(root).as_posix(),
                    "height": int(image_array.shape[0]),
                    "width": int(image_array.shape[1]),
                    "object_count": int(labels.max()),
                    "annotation_unique_values": int(len(np.unique(raw_mask))),
                    "annotation_unique_colors": int(
                        len(np.unique(raw_mask.reshape(-1, raw_mask.shape[2]), axis=0))
                    ) if raw_mask.ndim == 3 else None,
                    "annotation_encoding": (
                        "rgb_color"
                        if raw_mask.ndim == 3
                        else "binary_connected_components"
                        if len(np.unique(raw_mask)) <= 2
                        else "integer_instance_ids"
                    ),
                    "annotation_dtype": str(raw_mask.dtype),
                    "ambiguous_mask_path": str(ambiguous_path) if ambiguous_path else None,
                    "ambiguous_pixel_count": ambiguous_pixel_count,
                    "group_id": group_match.group(0).lower() if group_match else None,
                    "organ_metadata": organ_name,
                    "species_metadata": species_match.group(1) if species_match else None,
                    "metadata": relative_organ.as_posix(),
                }
            )
    unmatched_labels = sorted(
        path.relative_to(root).as_posix()
        for path in label_dirs_by_organ.values()
        for label_path in files
        if (label_path == path or path in label_path.parents) and label_path not in matched_label_paths
    )
    issues.extend(f"Unmatched instance annotation: {path}" for path in unmatched_labels)
    vague_mask_files = {
        path
        for organ_root in image_dirs_by_organ
        for path in files
        if (organ_root / "vague areas" / "mask binary") in path.parents
    }
    unmatched_ambiguous = sorted(
        path.relative_to(root).as_posix()
        for path in vague_mask_files - matched_ambiguous_paths
    )
    issues.extend(f"Unmatched vague-area annotation: {path}" for path in unmatched_ambiguous)
    if issues:
        shown = issues[:50]
        remainder = (
            f"\n- ... and {len(issues) - len(shown)} additional issues."
            if len(issues) > len(shown)
            else ""
        )
        raise ValueError("NuInsSeg dataset validation found issues:\n- " + "\n- ".join(shown) + remainder)
    if not rows:
        raise ValueError(f"No valid tissue-image/instance-label pairs found under {root}")
    return pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)


def decode_instance_mask(mask: np.ndarray, min_area: int = 1) -> np.ndarray:
    """Convert integer-label, indexed, RGB-color, or binary masks into instance IDs.

    Binary masks are split into connected components; touching nuclei in a binary
    annotation cannot be recovered and remain one component, which is reported.
    """
    if mask is None or mask.size == 0:
        raise ValueError("Annotation mask is empty or unreadable")
    if min_area < 0:
        raise ValueError("min_area cannot be negative.")
    if not (
        np.issubdtype(mask.dtype, np.number) or np.issubdtype(mask.dtype, np.bool_)
    ) or not np.isfinite(mask).all():
        raise ValueError("Annotation mask must contain finite numeric values.")
    if np.any(mask < 0):
        raise ValueError("Annotation mask contains negative labels.")
    if mask.ndim == 3:
        if mask.shape[2] == 1:
            mask = mask[:, :, 0]
        else:
            pixels = mask[:, :, :3].reshape(-1, 3)
            colors, inverse = np.unique(pixels, axis=0, return_inverse=True)
            labels = inverse.reshape(mask.shape[:2]).astype(np.int32) + 1
            background = np.all(colors == 0, axis=1)
            if not np.any(background):
                # Color masks without black background use their most frequent color
                # as background only if it occupies over half the image.
                counts = np.bincount(inverse, minlength=len(colors))
                if counts.max() > mask.shape[0] * mask.shape[1] // 2:
                    background[np.argmax(counts)] = True
            labels[np.isin(labels, np.flatnonzero(background) + 1)] = 0
            return _filter_small_instances(labels, min_area)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2-D or RGB mask, received shape {mask.shape}")
    values = np.unique(mask)
    if len(values) <= 2:
        binary = (mask > 0).astype(np.uint8)
        count, components = cv2.connectedComponents(binary, connectivity=8)
        warnings.warn(
            "Binary annotation does not encode explicit instance IDs; connected components "
            "are used and touching nuclei may be merged.",
            RuntimeWarning,
        )
        return _filter_small_instances(components.astype(np.int32), min_area)
    labels = mask.astype(np.int32, copy=False)
    return _filter_small_instances(labels, min_area)


def load_ambiguous_region(
    path: str | Path | None, expected_shape: tuple[int, int]
) -> np.ndarray | None:
    if path is None or pd.isna(path) or not str(path).strip():
        return None
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read ambiguous-area mask: {path}")
    if raw.shape[:2] != expected_shape:
        raise ValueError(f"Ambiguous-area mask dimensions do not match its image: {path}")
    return np.any(raw != 0, axis=2) if raw.ndim == 3 else raw != 0


def _filter_small_instances(labels: np.ndarray, min_area: int) -> np.ndarray:
    result = np.zeros(labels.shape, dtype=np.int32)
    next_id = 1
    for instance_id in np.unique(labels):
        if instance_id == 0:
            continue
        pixels = labels == instance_id
        if int(pixels.sum()) >= min_area:
            result[pixels] = next_id
            next_id += 1
    return result


def discover_pairs(root: str | Path) -> pd.DataFrame:
    """Find image/annotation pairs without assuming a fixed directory layout.

    Pairing uses normalized basenames first and relative directory proximity as
    a tie-breaker. Ambiguous and unmatched files are errors, never silently skipped.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root is not a directory: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    relative_parts = [path.relative_to(root).parts for path in files]
    has_nuinsseg_dirs = any(
        len(parts) >= 2 and _normalized_directory_name(parts[-2]) in {"tissue images", "label masks"}
        for parts in relative_parts
    )
    if has_nuinsseg_dirs:
        return _discover_nuinsseg_pairs(root, files)
    auxiliary_masks = [p for p in files if _has_path_token(p, AUXILIARY_TOKENS)]
    primary_files = [p for p in files if p not in auxiliary_masks]
    masks = [p for p in primary_files if _is_mask_path(p)]
    images = [p for p in primary_files if p not in masks]
    if not images:
        raise ValueError(f"No candidate images found under {root}")
    if not masks:
        raise ValueError(
            f"No candidate annotation masks found under {root}; inspect the extracted dataset "
            "and add its annotation convention explicitly."
        )
    mask_index: dict[str, list[Path]] = {}
    for mask in masks:
        mask_index.setdefault(_normalized_stem(mask), []).append(mask)
    auxiliary_index: dict[str, list[Path]] = {}
    for mask in auxiliary_masks:
        auxiliary_index.setdefault(_normalized_stem(mask), []).append(mask)
    rows: list[dict[str, Any]] = []
    matched_masks: set[Path] = set()
    issues: list[str] = []
    for image in images:
        candidates = mask_index.get(_normalized_stem(image), [])
        if len(candidates) > 1:
            same_parent = [p for p in candidates if p.parent == image.parent]
            candidates = same_parent or candidates
        if len(candidates) != 1:
            issues.append(
                f"{'Unmatched image' if not candidates else 'Ambiguous annotations'}: {image.relative_to(root)}"
            )
            continue
        mask = candidates[0]
        matched_masks.add(mask)
        image_array = cv2.imread(str(image), cv2.IMREAD_COLOR)
        raw_mask = cv2.imread(str(mask), cv2.IMREAD_UNCHANGED)
        if image_array is None:
            issues.append(f"Unreadable image: {image.relative_to(root)}")
            continue
        if raw_mask is None:
            issues.append(f"Unreadable annotation: {mask.relative_to(root)}")
            continue
        if image_array.shape[:2] != raw_mask.shape[:2]:
            issues.append(
                f"Dimension mismatch: {image.relative_to(root)} {image_array.shape[:2]} vs "
                f"{mask.relative_to(root)} {raw_mask.shape[:2]}"
            )
            continue
        auxiliary_candidates = auxiliary_index.get(_normalized_stem(image), [])
        if len(auxiliary_candidates) > 1:
            same_parent = [p for p in auxiliary_candidates if p.parent == image.parent]
            auxiliary_candidates = same_parent or auxiliary_candidates
        if len(auxiliary_candidates) > 1:
            issues.append(f"Ambiguous auxiliary masks for image: {image.relative_to(root)}")
            continue
        auxiliary_path = auxiliary_candidates[0] if auxiliary_candidates else None
        ambiguous_pixel_count = None
        if auxiliary_path is not None:
            auxiliary = cv2.imread(str(auxiliary_path), cv2.IMREAD_UNCHANGED)
            if auxiliary is None:
                issues.append(f"Unreadable auxiliary annotation: {auxiliary_path.relative_to(root)}")
                continue
            if auxiliary.shape[:2] != image_array.shape[:2]:
                issues.append(f"Auxiliary annotation dimension mismatch: {auxiliary_path.relative_to(root)}")
                continue
            ambiguous_pixel_count = int(np.any(auxiliary != 0, axis=2).sum()) if auxiliary.ndim == 3 else int(
                np.count_nonzero(auxiliary)
            )
            matched_masks.add(auxiliary_path)
        try:
            labels = decode_instance_mask(raw_mask)
        except ValueError as exc:
            issues.append(f"Malformed annotation {mask.relative_to(root)}: {exc}")
            continue
        relative_path = image.relative_to(root).as_posix()
        group_match = GROUP_PATTERN.search(relative_path)
        normalized_path = re.sub(r"[\s-]+", "_", relative_path.lower())
        organ_match = next(
            (
                organ
                for organ, aliases in ORGAN_ALIASES.items()
                if any(
                    re.search(rf"(?:^|[/_]){re.escape(alias)}(?:$|[/_])", normalized_path)
                    for alias in aliases
                )
            ),
            None,
        )
        species_match = re.search(r"(?:^|[/_])(human|mouse)(?:$|[/_])", normalized_path)
        group_id = group_match.group(0).lower() if group_match else None
        rows.append(
            {
                "image_path": str(image),
                "mask_path": str(mask),
                "image_id": image.relative_to(root).as_posix(),
                "height": int(image_array.shape[0]),
                "width": int(image_array.shape[1]),
                "object_count": int(labels.max()),
                "annotation_unique_values": int(len(np.unique(raw_mask))),
                "annotation_unique_colors": int(
                    len(np.unique(raw_mask.reshape(-1, raw_mask.shape[2]), axis=0))
                ) if raw_mask.ndim == 3 else None,
                "annotation_encoding": (
                    "rgb_color"
                    if raw_mask.ndim == 3
                    else "binary_connected_components"
                    if len(np.unique(raw_mask)) <= 2
                    else "integer_instance_ids"
                ),
                "annotation_dtype": str(raw_mask.dtype),
                "ambiguous_mask_path": str(auxiliary_path) if auxiliary_path else None,
                "ambiguous_pixel_count": ambiguous_pixel_count,
                "group_id": group_id,
                "organ_metadata": organ_match,
                "species_metadata": species_match.group(1) if species_match else None,
                "metadata": "/".join(image.relative_to(root).parts[:-1]),
            }
        )
    unmatched_masks = sorted(
        p.relative_to(root).as_posix()
        for p in (set(masks) - matched_masks) | (set(auxiliary_masks) - matched_masks)
    )
    issues.extend(f"Unmatched annotation: {p}" for p in unmatched_masks)
    if issues:
        shown = issues[:50]
        remainder = f"\n- ... and {len(issues) - len(shown)} additional issues." if len(issues) > len(shown) else ""
        raise ValueError("Dataset validation found issues:\n- " + "\n- ".join(shown) + remainder)
    return pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)


def make_splits(
    manifest: pd.DataFrame,
    seed: int = 19,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, list[str]]:
    fractions = np.asarray([train_fraction, validation_fraction, test_fraction], dtype=float)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Split fractions must be positive and sum to 1.")
    if manifest.empty or "image_id" not in manifest:
        raise ValueError("Manifest must contain at least one image_id.")
    ids = manifest["image_id"].astype(str).to_numpy()
    if len(set(ids)) != len(ids):
        raise ValueError("Manifest contains duplicate image_id entries.")
    groups = manifest.get("group_id")
    has_groups = groups is not None and groups.notna().all() and groups.nunique() > 2
    if has_groups:
        group_values = groups.astype(str).to_numpy()
        first = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        train_val_idx, test_idx = next(first.split(ids, groups=group_values))
        relative_val = validation_fraction / (train_fraction + validation_fraction)
        second = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1)
        train_rel, val_rel = next(second.split(ids[train_val_idx], groups=group_values[train_val_idx]))
        train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]
    else:
        train_val, test = train_test_split(ids, test_size=test_fraction, random_state=seed, shuffle=True)
        relative_val = validation_fraction / (train_fraction + validation_fraction)
        train, val = train_test_split(train_val, test_size=relative_val, random_state=seed + 1, shuffle=True)
        result = {
            "train": sorted(train.tolist()),
            "validation": sorted(val.tolist()),
            "test": sorted(test.tolist()),
        }
        validate_splits(result, manifest)
        return result
    result = {
        "train": sorted(ids[train_idx].tolist()),
        "validation": sorted(ids[val_idx].tolist()),
        "test": sorted(ids[test_idx].tolist()),
    }
    if any(not result[key] for key in result):
        raise ValueError("Grouping produced an empty split; use a different grouping or more specimens.")
    validate_splits(result, manifest)
    return result


def validate_splits(splits: dict[str, list[str]], manifest: pd.DataFrame) -> None:
    required = {"train", "validation", "test"}
    if set(splits) != required:
        raise ValueError(f"Splits must contain exactly {sorted(required)}.")
    if any(not splits[key] for key in required):
        raise ValueError("Train, validation, and test splits must all be non-empty.")
    all_ids = [str(item) for values in splits.values() for item in values]
    manifest_ids = set(manifest["image_id"].astype(str))
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != manifest_ids:
        raise ValueError("Split manifests overlap or fail to cover the dataset exactly.")
    groups = manifest.get("group_id")
    if groups is not None and groups.notna().all() and groups.nunique() > 2:
        group_by_id = dict(zip(manifest["image_id"].astype(str), groups.astype(str)))
        group_sets = {
            split: {group_by_id[str(image_id)] for image_id in splits[split]}
            for split in required
        }
        if (
            group_sets["train"] & group_sets["validation"]
            or group_sets["train"] & group_sets["test"]
            or group_sets["validation"] & group_sets["test"]
        ):
            raise ValueError("Specimen/patient groups overlap across splits.")


def save_splits(splits: dict[str, list[str]], path: str | Path, manifest: pd.DataFrame) -> None:
    validate_splits(splits, manifest)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits, indent=2), encoding="utf-8")


class NucleiDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        image_ids: list[str],
        image_size: int = 1024,
        augment: bool = False,
        min_instance_area: int = 8,
    ) -> None:
        self.rows = manifest.set_index("image_id").loc[image_ids].reset_index()
        self.image_size = image_size
        self.augment = augment
        self.min_instance_area = min_instance_area

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        row = self.rows.iloc[index]
        image = cv2.imread(row.image_path, cv2.IMREAD_COLOR)
        raw_mask = cv2.imread(row.mask_path, cv2.IMREAD_UNCHANGED)
        if image is None or raw_mask is None:
            raise FileNotFoundError(f"Unreadable image/mask pair: {row.image_path}, {row.mask_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        try:
            labels = decode_instance_mask(raw_mask, self.min_instance_area)
        except ValueError as exc:
            raise ValueError(f"Malformed annotation {row.mask_path}: {exc}") from exc
        ambiguous_path = row.get("ambiguous_mask_path")
        ambiguous = load_ambiguous_region(ambiguous_path, labels.shape)
        if ambiguous is not None:
            labels[ambiguous] = 0
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        labels = cv2.resize(labels, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            if np.random.rand() < 0.5:
                image, labels = cv2.flip(image, 1), cv2.flip(labels, 1)
            if np.random.rand() < 0.5:
                image, labels = cv2.flip(image, 0), cv2.flip(labels, 0)
            turns = int(np.random.randint(0, 4))
            image, labels = np.rot90(image, turns).copy(), np.rot90(labels, turns).copy()
            if np.random.rand() < 0.5:
                alpha = float(np.random.uniform(0.9, 1.1))
                beta = float(np.random.uniform(-8, 8))
                image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        instance_ids = [int(value) for value in np.unique(labels) if value > 0]
        masks = np.stack([labels == value for value in instance_ids]) if instance_ids else np.zeros(
            (0, self.image_size, self.image_size), dtype=bool
        )
        boxes, keep_masks = [], []
        for mask in masks:
            ys, xs = np.where(mask)
            if len(xs) < self.min_instance_area:
                continue
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            keep_masks.append(mask)
        mask_array = (
            np.asarray(keep_masks, dtype=np.uint8)
            if keep_masks
            else np.zeros((0, self.image_size, self.image_size), dtype=np.uint8)
        )
        mask_tensor = torch.as_tensor(mask_array)
        box_tensor = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        areas = mask_tensor.flatten(1).sum(1).to(torch.float32)
        target = {
            "boxes": box_tensor,
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
            "masks": mask_tensor,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": areas,
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        tensor_image = torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div_(255.0)
        return tensor_image, target


def collate_fn(batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    return tuple(zip(*batch))
