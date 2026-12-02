
"""Prepare and audit contextual window reference indices."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import DryBeanWindowDataset
from src.windowing import build_neighbor_indices


def main():
    with (ROOT / "configs/experiment.yaml").open(
        "r", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    processed_dir = ROOT / "data/processed"
    output_dir = processed_dir / "windows"
    results_dir = ROOT / "results/windowing"

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    partitions = {}

    for name in ("train", "validation", "test"):
        with np.load(
            processed_dir / f"{name}.npz",
            allow_pickle=False,
        ) as data:
            partitions[name] = {
                key: data[key] for key in data.files
            }

    sizes = config["window"]["sizes"]
    X_train = partitions["train"]["X"]

    print("=" * 65)
    print("CONTEXTUAL WINDOW PREPARATION")
    print("=" * 65)

    neighbors = build_neighbor_indices(
        partitions,
        max_window_size=max(sizes),
    )

    summary = []

    for name, partition in partitions.items():
        indices = neighbors[name]

        np.save(
            output_dir / f"{name}_neighbors.npy",
            indices,
        )

        print(
            f"\n{name.upper()} REFERENCES: "
            f"{indices.shape}"
        )

        for size in sizes:
            dataset = DryBeanWindowDataset(
                X=partition["X"],
                y=partition["y"],
                X_train=X_train,
                neighbor_indices=indices,
                window_size=size,
            )

            for i in range(len(dataset)):
                window, label = dataset[i]

                if window.shape != (size, 16):
                    raise ValueError("Window shape mismatch.")

                if not torch.isfinite(window).all():
                    raise ValueError("Non-finite window.")

                if not np.array_equal(
                    window[-1].numpy(),
                    partition["X"][i],
                ):
                    raise ValueError("Target position mismatch.")

                if label.item() != partition["y"][i]:
                    raise ValueError("Target label mismatch.")

                expected_context = X_train[
                    indices[i, :size - 1][::-1]
                ]

                if not np.array_equal(
                    window[:-1].numpy(),
                    expected_context,
                ):
                    raise ValueError("Context mismatch.")

            loader = DataLoader(
                dataset,
                batch_size=128,
                shuffle=False,
                num_workers=0,
            )

            batch_X, batch_y = next(iter(loader))

            if batch_X.shape != (128, size, 16):
                raise ValueError("Batch shape mismatch.")

            if batch_y.shape != (128,):
                raise ValueError("Label batch mismatch.")

            record = {
                "partition": name,
                "window_size": int(size),
                "samples": len(dataset),
                "features": 16,
                "batch_shape": list(batch_X.shape),
                "reference_partition": "train",
                "target_position": "last",
                "labels_used_for_neighbor_search": False,
                "validation": "PASS",
            }

            summary.append(record)

            print(
                f"WINDOW={size:>2} | "
                f"SAMPLES={len(dataset):>5} | "
                f"BATCH={tuple(batch_X.shape)} | PASS"
            )

    with (results_dir / "window_audit.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("WINDOW PREPARATION: PASS")
    print("WINDOW VALIDATION: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
