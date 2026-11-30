"""Inspect, validate, and split an extracted NuInsSeg directory."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import discover_pairs, make_splits, save_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Extracted dataset root to inspect")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--validation", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = discover_pairs(args.dataset_root)
    manifest.to_csv(output / "manifest.csv", index=False)
    splits = make_splits(manifest, args.seed, args.train, args.validation, args.test)
    save_splits(splits, output / "splits.json", manifest)
    counts = manifest["object_count"]
    summary = {
        "image_count": int(len(manifest)),
        "instance_count": int(counts.sum()),
        "mean_instances_per_image": float(counts.mean()),
        "median_instances_per_image": float(counts.median()),
        "height_min_max": [int(manifest.height.min()), int(manifest.height.max())],
        "width_min_max": [int(manifest.width.min()), int(manifest.width.max())],
        "group_metadata_available": bool(manifest.group_id.notna().all()),
        "organ_metadata_counts": {
            str(key): int(value)
            for key, value in manifest["organ_metadata"].value_counts(dropna=True).items()
        },
        "species_metadata_counts": {
            str(key): int(value)
            for key, value in manifest["species_metadata"].value_counts(dropna=True).items()
        },
        "ambiguous_mask_image_count": int(manifest["ambiguous_mask_path"].notna().sum()),
        "ambiguous_region_pixels": int(manifest["ambiguous_pixel_count"].fillna(0).sum()),
        "split_sizes": {key: len(value) for key, value in splits.items()},
    }
    (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.Series(summary).to_string())
    print(f"Manifest: {output / 'manifest.csv'}")
    print(f"Splits: {output / 'splits.json'}")


if __name__ == "__main__":
    main()
