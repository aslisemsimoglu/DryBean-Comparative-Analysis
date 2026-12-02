
"""Verify saved checkpoints through independent inference."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import DryBeanWindowDataset
from src.models.factory import build_model
from src.trainer import evaluate

from torch.utils.data import DataLoader


def require(condition, message):
    """Raise an error when verification fails."""

    if not condition:
        raise RuntimeError(message)


def load_partition(name):
    """Load processed samples and contextual references."""

    directory = ROOT / "data/processed"

    with np.load(
        directory / f"{name}.npz",
        allow_pickle=False,
    ) as data:
        partition = {
            key: data[key] for key in data.files
        }

    partition["neighbors"] = np.load(
        directory / "windows" / f"{name}_neighbors.npy",
        allow_pickle=False,
    )

    return partition


def make_loader(partition, X_train, window, batch_size):
    """Construct a deterministic evaluation loader."""

    dataset = DryBeanWindowDataset(
        X=partition["X"],
        y=partition["y"],
        X_train=X_train,
        neighbor_indices=partition["neighbors"],
        window_size=window,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )


def main():
    with (ROOT / "configs/experiment.yaml").open(
        "r", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    require(
        torch.cuda.is_available(),
        "CUDA is unavailable.",
    )

    device = torch.device("cuda")
    criterion = nn.CrossEntropyLoss()

    results = ROOT / "results"

    experiments = pd.read_csv(
        results
        / "statistical_analysis"
        / "all_experiment_results.csv"
    )

    require(
        len(experiments) == 54,
        "Incomplete experiment inventory.",
    )

    train = load_partition("train")
    validation = load_partition("validation")
    test = load_partition("test")

    loaders = {}

    for window in config["window"]["sizes"]:
        for name, partition in (
            ("validation", validation),
            ("test", test),
        ):
            loaders[(name, window)] = make_loader(
                partition,
                train["X"],
                window,
                config["training"]["batch_size"],
            )

    probability_columns = [
        f"probability_{i}"
        for i in range(config["data"]["num_classes"])
    ]

    records = []

    print("=" * 80)
    print("CHECKPOINT INFERENCE VERIFICATION")
    print("=" * 80)

    for number, row in enumerate(
        experiments.itertuples(index=False),
        start=1,
    ):
        run_id = row.run_id

        with (
            results / "metrics" / f"{run_id}.json"
        ).open("r", encoding="utf-8") as file:
            saved_metrics = json.load(file)

        checkpoint = torch.load(
            ROOT / "models/checkpoints" / f"{run_id}.pt",
            map_location=device,
            weights_only=True,
        )

        model = build_model(
            row.architecture,
            config,
            float(row.dropout),
        ).to(device)

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        model.eval()

        validation_metrics, val_labels, _ = evaluate(
            model,
            loaders[("validation", row.window_size)],
            criterion,
            device,
        )

        test_metrics, test_labels, probabilities = evaluate(
            model,
            loaders[("test", row.window_size)],
            criterion,
            device,
        )

        require(
            np.array_equal(
                val_labels,
                validation["y"],
            ),
            f"{run_id}: Validation label mismatch.",
        )

        require(
            np.array_equal(
                test_labels,
                test["y"],
            ),
            f"{run_id}: Test label mismatch.",
        )

        saved_predictions = pd.read_csv(
            results / "predictions" / f"{run_id}.csv"
        )

        require(
            np.array_equal(
                saved_predictions["sample_index"].to_numpy(),
                test["indices"],
            ),
            f"{run_id}: Sample identity mismatch.",
        )

        saved_probabilities = saved_predictions[
            probability_columns
        ].to_numpy()

        saved_classes = saved_predictions[
            "y_pred"
        ].to_numpy()

        reproduced_classes = probabilities.argmax(axis=1)

        require(
            probabilities.shape == saved_probabilities.shape,
            f"{run_id}: Probability shape mismatch.",
        )

        require(
            np.isfinite(probabilities).all(),
            f"{run_id}: Non-finite probabilities.",
        )

        max_probability_difference = float(
            np.abs(
                probabilities - saved_probabilities
            ).max()
        )

        class_mismatches = int(
            np.count_nonzero(
                reproduced_classes != saved_classes
            )
        )

        require(
            np.allclose(
                probabilities,
                saved_probabilities,
                atol=1e-5,
                rtol=1e-5,
            ),
            f"{run_id}: Probability reproduction failed.",
        )

        require(
            class_mismatches == 0,
            f"{run_id}: Predicted class mismatch.",
        )

        metric_differences = {}

        for partition, calculated in (
            ("validation", validation_metrics),
            ("test", test_metrics),
        ):
            for metric, value in calculated.items():

                original = saved_metrics[
                    f"{partition}_metrics"
                ][metric]

                difference = abs(value - original)

                metric_differences[
                    f"{partition}_{metric}"
                ] = float(difference)

                require(
                    np.isclose(
                        value,
                        original,
                        atol=1e-5,
                        rtol=0,
                    ),
                    f"{run_id}: {partition} "
                    f"{metric} mismatch.",
                )

        records.append({
            "run_id": run_id,
            "architecture": row.architecture,
            "window_size": int(row.window_size),
            "dropout": float(row.dropout),
            "seed": int(row.seed),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "validation_samples": len(val_labels),
            "test_samples": len(test_labels),
            "class_mismatches": class_mismatches,
            "max_probability_difference": (
                max_probability_difference
            ),
            "max_metric_difference": max(
                metric_differences.values()
            ),
            "status": "PASS",
        })

        print(
            f"[{number:02d}/54] "
            f"{run_id:25} | "
            f"VAL={len(val_labels)} | "
            f"TEST={len(test_labels)} | "
            f"MISMATCH={class_mismatches} | "
            f"MAX_DIFF={max_probability_difference:.3e} "
            f"| PASS",
            flush=True,
        )

        del model, checkpoint

    output = results / "checkpoint_verification"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(records).to_csv(
        output / "checkpoint_verification.csv",
        index=False,
    )

    summary = {
        "verified_checkpoints": len(records),
        "validation_inferences": sum(
            record["validation_samples"]
            for record in records
        ),
        "test_inferences": sum(
            record["test_samples"]
            for record in records
        ),
        "total_class_mismatches": sum(
            record["class_mismatches"]
            for record in records
        ),
        "max_probability_difference": max(
            record["max_probability_difference"]
            for record in records
        ),
        "max_metric_difference": max(
            record["max_metric_difference"]
            for record in records
        ),
        "status": "PASS",
    }

    with (
        output / "checkpoint_verification.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("=" * 80)
    print(json.dumps(summary, indent=4))
    print("=" * 80)
    print("CHECKPOINT VERIFICATION: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
