
"""Audit experiment artifacts and independently verify reported metrics."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import compute_metrics


def require(condition, message):
    """Raise an explicit error when an audit condition fails."""

    if not condition:
        raise RuntimeError(message)


def main():
    with (ROOT / "configs/experiment.yaml").open(
        "r", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    with np.load(
        ROOT / "data/processed/test.npz",
        allow_pickle=False,
    ) as data:
        test_indices = data["indices"]
        test_labels = data["y"]

    results = ROOT / "results"
    output = results / "statistical_analysis"

    output.mkdir(parents=True, exist_ok=True)

    combinations = list(itertools.product(
        config["model"]["architectures"],
        config["window"]["sizes"],
        config["model"]["dropout_rates"],
        config["training"]["seeds"],
    ))

    expected_epochs = config["training"]["epochs"]
    expected_classes = config["data"]["num_classes"]

    rows = []
    audit_records = []
    expected_ids = set()

    print("=" * 80)
    print("COMPREHENSIVE EXPERIMENT RESULT AUDIT")
    print("=" * 80)

    for architecture, window, dropout, seed in combinations:

        run_id = (
            f"{architecture.lower()}"
            f"_w{window}"
            f"_d{int(round(dropout * 100)):02d}"
            f"_s{seed}"
        )

        expected_ids.add(run_id)

        metrics_path = results / "metrics" / f"{run_id}.json"

        history_path = (
            results / "training_history" / f"{run_id}.csv"
        )

        prediction_path = (
            results / "predictions" / f"{run_id}.csv"
        )

        checkpoint_path = (
            ROOT / "models/checkpoints" / f"{run_id}.pt"
        )

        log_path = (
            ROOT / "logs/experiments" / f"{run_id}.log"
        )

        for path in (
            metrics_path,
            history_path,
            prediction_path,
            checkpoint_path,
            log_path,
        ):
            require(
                path.is_file() and path.stat().st_size > 0,
                f"{run_id}: Missing artifact {path.name}",
            )

        with metrics_path.open(
            "r", encoding="utf-8"
        ) as file:
            metrics = json.load(file)

        expected_metadata = {
            "run_id": run_id,
            "architecture": architecture,
            "window_size": window,
            "dropout": dropout,
            "seed": seed,
            "epochs": expected_epochs,
            "pilot": False,
            "batch_size": config["training"]["batch_size"],
            "learning_rate": config["training"]["learning_rate"],
            "hidden_size": config["model"]["hidden_size"],
            "num_layers": config["model"]["num_layers"],
        }

        for key, value in expected_metadata.items():
            require(
                metrics.get(key) == value,
                f"{run_id}: Metadata mismatch: {key}",
            )

        history = pd.read_csv(history_path)

        require(
            len(history) == expected_epochs,
            f"{run_id}: Incorrect epoch count",
        )

        require(
            np.array_equal(
                history["epoch"].to_numpy(),
                np.arange(1, expected_epochs + 1),
            ),
            f"{run_id}: Invalid epoch sequence",
        )

        require(
            np.isfinite(
                history.select_dtypes(
                    include=np.number
                ).to_numpy()
            ).all(),
            f"{run_id}: Non-finite training history",
        )

        for column in history.columns:
            if (
                "accuracy" in column
                or "macro_f1" in column
            ):
                require(
                    history[column].between(0, 1).all(),
                    f"{run_id}: Invalid {column}",
                )

            if "loss" in column or "time_seconds" in column:
                require(
                    (history[column] >= 0).all(),
                    f"{run_id}: Negative {column}",
                )

        best_index = history["validation_macro_f1"].idxmax()
        best_row = history.loc[best_index]

        require(
            int(best_row["epoch"]) == metrics["best_epoch"],
            f"{run_id}: Best epoch mismatch",
        )

        require(
            np.isclose(
                best_row["validation_macro_f1"],
                metrics["best_validation_macro_f1"],
                atol=1e-10,
                rtol=0,
            ),
            f"{run_id}: Best validation score mismatch",
        )

        validation_mapping = {
            "accuracy": "validation_accuracy",
            "macro_f1": "validation_macro_f1",
            "balanced_accuracy": "validation_balanced_accuracy",
            "loss": "validation_loss",
        }

        for metric, column in validation_mapping.items():
            require(
                np.isclose(
                    best_row[column],
                    metrics["validation_metrics"][metric],
                    atol=1e-5,
                    rtol=0,
                ),
                f"{run_id}: Validation mismatch: {metric}",
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        require(
            checkpoint["epoch"] == metrics["best_epoch"],
            f"{run_id}: Checkpoint epoch mismatch",
        )

        require(
            np.isclose(
                checkpoint["validation_macro_f1"],
                metrics["best_validation_macro_f1"],
                atol=1e-10,
                rtol=0,
            ),
            f"{run_id}: Checkpoint score mismatch",
        )

        state = checkpoint["model_state_dict"]

        require(
            all(
                torch.isfinite(tensor).all().item()
                for tensor in state.values()
            ),
            f"{run_id}: Non-finite model weights",
        )

        parameter_count = sum(
            tensor.numel() for tensor in state.values()
        )

        require(
            parameter_count == metrics["parameter_count"],
            f"{run_id}: Parameter count mismatch",
        )

        predictions = pd.read_csv(prediction_path)

        require(
            len(predictions) == len(test_labels),
            f"{run_id}: Incorrect prediction count",
        )

        require(
            np.array_equal(
                predictions["sample_index"].to_numpy(),
                test_indices,
            ),
            f"{run_id}: Test sample identity mismatch",
        )

        y_true = predictions["y_true"].to_numpy()
        y_pred = predictions["y_pred"].to_numpy()

        require(
            np.array_equal(y_true, test_labels),
            f"{run_id}: Test label mismatch",
        )

        probability_columns = [
            f"probability_{i}"
            for i in range(expected_classes)
        ]

        probabilities = predictions[
            probability_columns
        ].to_numpy()

        require(
            np.isfinite(probabilities).all(),
            f"{run_id}: Non-finite probabilities",
        )

        require(
            np.all(
                (probabilities >= 0)
                & (probabilities <= 1)
            ),
            f"{run_id}: Invalid probability range",
        )

        require(
            np.allclose(
                probabilities.sum(axis=1),
                1.0,
                atol=1e-6,
                rtol=0,
            ),
            f"{run_id}: Probability normalization failed",
        )

        require(
            np.array_equal(
                probabilities.argmax(axis=1),
                y_pred,
            ),
            f"{run_id}: Prediction mismatch",
        )

        recalculated = compute_metrics(
            y_true,
            probabilities,
        )

        for metric, value in recalculated.items():
            require(
                np.isclose(
                    value,
                    metrics["test_metrics"][metric],
                    atol=1e-6,
                    rtol=0,
                ),
                f"{run_id}: Test metric mismatch: {metric}",
            )

        for partition in ("validation", "test"):
            for metric, value in metrics[
                f"{partition}_metrics"
            ].items():

                require(
                    np.isfinite(value),
                    f"{run_id}: Non-finite {partition} metric",
                )

                if metric == "loss":
                    require(
                        value >= 0,
                        f"{run_id}: Negative loss",
                    )
                else:
                    require(
                        0 <= value <= 1,
                        f"{run_id}: Invalid metric range",
                    )

        row = {
            "run_id": run_id,
            "architecture": architecture,
            "window_size": window,
            "dropout": dropout,
            "seed": seed,
            "epochs": expected_epochs,
            "best_epoch": metrics["best_epoch"],
            "parameter_count": parameter_count,
            "training_time_seconds": (
                metrics["training_time_seconds"]
            ),
            "peak_gpu_memory_mb": (
                metrics["peak_gpu_memory_mb"]
            ),
        }

        for partition in ("validation", "test"):
            for metric, value in metrics[
                f"{partition}_metrics"
            ].items():
                row[f"{partition}_{metric}"] = value

        rows.append(row)

        audit_records.append({
            "run_id": run_id,
            "epochs_verified": len(history),
            "predictions_verified": len(predictions),
            "checkpoint_verified": True,
            "recalculated_metrics_verified": True,
            "status": "PASS",
        })

        print(
            f"{run_id:25} | "
            f"EPOCHS={len(history):2} | "
            f"PRED={len(predictions):4} | "
            f"ACC={recalculated['accuracy']:.6f} | "
            f"F1={recalculated['macro_f1']:.6f} | PASS"
        )

    inventories = [
        (results / "metrics", "*.json"),
        (results / "training_history", "*.csv"),
        (results / "predictions", "*.csv"),
        (ROOT / "models/checkpoints", "*.pt"),
        (ROOT / "logs/experiments", "*.log"),
    ]

    for directory, pattern in inventories:
        actual_ids = {
            path.stem for path in directory.glob(pattern)
        }

        require(
            actual_ids == expected_ids,
            f"Unexpected inventory: {directory}",
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        output / "all_experiment_results.csv",
        index=False,
    )

    summary = {
        "expected_experiments": len(combinations),
        "validated_experiments": len(audit_records),
        "verified_epochs": sum(
            record["epochs_verified"]
            for record in audit_records
        ),
        "verified_predictions": sum(
            record["predictions_verified"]
            for record in audit_records
        ),
        "total_training_time_seconds": float(
            df["training_time_seconds"].sum()
        ),
        "failed_experiments": 0,
        "status": "PASS",
        "experiments": audit_records,
    }

    with (output / "result_audit.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    grouped = df.groupby(
        ["architecture", "window_size", "dropout"],
        as_index=False,
    ).agg(
        runs=("seed", "count"),
        validation_f1_mean=("validation_macro_f1", "mean"),
        validation_f1_std=("validation_macro_f1", "std"),
        test_accuracy_mean=("test_accuracy", "mean"),
        test_accuracy_std=("test_accuracy", "std"),
        test_f1_mean=("test_macro_f1", "mean"),
        test_f1_std=("test_macro_f1", "std"),
        test_auc_mean=("test_roc_auc_ovr_macro", "mean"),
        training_time_mean=("training_time_seconds", "mean"),
        gpu_memory_mean=("peak_gpu_memory_mb", "mean"),
    )

    require(
        len(grouped) == 18 and (grouped["runs"] == 3).all(),
        "Incomplete factorial experiment matrix",
    )

    grouped = grouped.sort_values(
        ["validation_f1_mean", "architecture",
         "window_size", "dropout"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    grouped.insert(
        0, "validation_rank", np.arange(1, len(grouped) + 1)
    )

    grouped.to_csv(
        output / "configuration_summary.csv",
        index=False,
    )

    best = grouped.iloc[0].to_dict()

    with (output / "selected_configuration.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(best, file, indent=4)

    print("\n" + "=" * 80)
    print("CONFIGURATION SUMMARY")
    print("Ranking criterion: Mean validation Macro F1")
    print("=" * 80)

    display_columns = [
        "validation_rank",
        "architecture",
        "window_size",
        "dropout",
        "validation_f1_mean",
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_f1_mean",
        "test_f1_std",
        "training_time_mean",
    ]

    print(
        grouped[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 80)
    print("SELECTED CONFIGURATION")
    print("=" * 80)
    print(json.dumps(best, indent=4))

    print("\n" + "=" * 80)
    print("AUDIT SUMMARY")
    print("=" * 80)
    print("Validated experiments:", len(audit_records))
    print("Verified epochs:", summary["verified_epochs"])
    print("Verified predictions:", summary["verified_predictions"])
    print("Failed experiments:", summary["failed_experiments"])
    print("RESULT AUDIT: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
