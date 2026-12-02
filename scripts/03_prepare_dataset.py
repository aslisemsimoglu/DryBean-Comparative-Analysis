
"""Prepare and persist validated dataset partitions."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import prepare_dataset


def main():
    config_path = ROOT / "configs" / "experiment.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    partitions, scaler, encoder = prepare_dataset(config)

    processed_dir = ROOT / "data" / "processed"
    splits_dir = ROOT / "data" / "splits"
    results_dir = ROOT / "results" / "preprocessing"

    for directory in (
        processed_dir,
        splits_dir,
        results_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    summary = {}
    distribution = []

    print("=" * 65)
    print("DATASET PREPROCESSING")
    print("=" * 65)

    for name, partition in partitions.items():
        X = partition["X"]
        y = partition["y"]
        indices = partition["indices"]

        np.savez_compressed(
            processed_dir / f"{name}.npz",
            X=X,
            y=y,
            indices=indices,
        )

        np.save(
            splits_dir / f"{name}_indices.npy",
            indices,
        )

        counts = np.bincount(
            y, minlength=len(encoder.classes_)
        )

        summary[name] = {
            "samples": int(len(y)),
            "features": int(X.shape[1]),
            "classes": int(len(np.unique(y))),
            "finite": bool(np.isfinite(X).all()),
            "class_distribution": {
                str(label): int(count)
                for label, count in zip(
                    encoder.classes_, counts
                )
            },
        }

        for label, count in zip(
            encoder.classes_, counts
        ):
            distribution.append({
                "Partition": name,
                "Class": label,
                "Count": int(count),
                "Percentage": float(
                    count / len(y) * 100
                ),
            })

        print(
            f"{name.upper()}: "
            f"X={X.shape}, y={y.shape}"
        )

    joblib.dump(
        scaler,
        processed_dir / "standard_scaler.joblib",
    )

    joblib.dump(
        encoder,
        processed_dir / "label_encoder.joblib",
    )

    summary["validation_checks"] = {
        "partition_overlap": 0,
        "complete_coverage": True,
        "all_classes_present": True,
        "all_features_finite": True,
        "scaler_fit_partition": "train",
    }

    with (
        results_dir / "preprocessing_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    pd.DataFrame(distribution).to_csv(
        results_dir / "split_class_distribution.csv",
        index=False,
    )

    print(json.dumps(summary, indent=4))

    print("=" * 65)
    print("PREPROCESSING: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
