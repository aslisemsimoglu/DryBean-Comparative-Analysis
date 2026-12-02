
"""Analyze architecture, window size, and dropout effects."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/statistical_analysis"


def main():
    df = pd.read_csv(
        OUTPUT / "all_experiment_results.csv"
    )

    if len(df) != 54:
        raise RuntimeError("Incomplete experiment inventory.")

    factors = [
        "architecture",
        "window_size",
        "dropout",
    ]

    metrics = [
        "validation_accuracy",
        "validation_macro_f1",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_weighted_f1",
        "test_roc_auc_ovr_macro",
        "test_loss",
        "training_time_seconds",
        "peak_gpu_memory_mb",
        "best_epoch",
    ]

    df["accuracy_generalization_gap"] = (
        df["validation_accuracy"]
        - df["test_accuracy"]
    )

    df["f1_generalization_gap"] = (
        df["validation_macro_f1"]
        - df["test_macro_f1"]
    )

    metrics.extend([
        "accuracy_generalization_gap",
        "f1_generalization_gap",
    ])

    if not np.isfinite(df[metrics].to_numpy()).all():
        raise RuntimeError("Non-finite metric values.")

    groupings = {
        "architecture_effect": ["architecture"],
        "window_size_effect": ["window_size"],
        "dropout_effect": ["dropout"],
        "architecture_window_effect": [
            "architecture", "window_size"
        ],
        "architecture_dropout_effect": [
            "architecture", "dropout"
        ],
        "window_dropout_effect": [
            "window_size", "dropout"
        ],
        "full_factorial_summary": factors,
    }

    print("=" * 80)
    print("FACTORIAL EXPERIMENT ANALYSIS")
    print("=" * 80)

    for name, columns in groupings.items():

        grouped = df.groupby(columns)[metrics].agg(
            ["mean", "std", "min", "max"]
        )

        grouped.columns = [
            f"{metric}_{statistic}"
            for metric, statistic in grouped.columns
        ]

        grouped = grouped.reset_index()

        grouped.to_csv(
            OUTPUT / f"{name}.csv",
            index=False,
        )

        display = columns + [
            "validation_macro_f1_mean",
            "test_accuracy_mean",
            "test_macro_f1_mean",
            "training_time_seconds_mean",
        ]

        print(f"\n{name.upper()}")
        print(
            grouped[display].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

    stability = df.groupby(
        factors, as_index=False
    ).agg(
        runs=("seed", "count"),
        accuracy_mean=("test_accuracy", "mean"),
        accuracy_std=("test_accuracy", "std"),
        f1_mean=("test_macro_f1", "mean"),
        f1_std=("test_macro_f1", "std"),
        validation_f1_mean=(
            "validation_macro_f1", "mean"
        ),
        validation_f1_std=(
            "validation_macro_f1", "std"
        ),
    )

    stability["accuracy_range"] = (
        df.groupby(factors)["test_accuracy"]
        .agg(lambda x: x.max() - x.min())
        .to_numpy()
    )

    stability["f1_range"] = (
        df.groupby(factors)["test_macro_f1"]
        .agg(lambda x: x.max() - x.min())
        .to_numpy()
    )

    stability.to_csv(
        OUTPUT / "seed_stability_analysis.csv",
        index=False,
    )

    paired = df.pivot(
        index=["window_size", "dropout", "seed"],
        columns="architecture",
        values=[
            "validation_macro_f1",
            "test_accuracy",
            "test_macro_f1",
            "training_time_seconds",
        ],
    )

    differences = pd.DataFrame(index=paired.index)

    for metric in [
        "validation_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "training_time_seconds",
    ]:
        differences[f"{metric}_rnn_minus_lstm"] = (
            paired[(metric, "RNN")]
            - paired[(metric, "LSTM")]
        )

    differences = differences.reset_index()

    differences.to_csv(
        OUTPUT / "paired_architecture_comparison.csv",
        index=False,
    )

    gap_columns = [
        "run_id",
        "architecture",
        "window_size",
        "dropout",
        "seed",
        "validation_accuracy",
        "test_accuracy",
        "validation_macro_f1",
        "test_macro_f1",
        "accuracy_generalization_gap",
        "f1_generalization_gap",
    ]

    df[gap_columns].to_csv(
        OUTPUT / "generalization_gap_analysis.csv",
        index=False,
    )

    summary = {
        "experiments": len(df),
        "configurations": len(stability),
        "paired_architecture_conditions": len(differences),
        "mean_test_accuracy": float(
            df["test_accuracy"].mean()
        ),
        "mean_test_macro_f1": float(
            df["test_macro_f1"].mean()
        ),
        "mean_accuracy_generalization_gap": float(
            df["accuracy_generalization_gap"].mean()
        ),
        "mean_f1_generalization_gap": float(
            df["f1_generalization_gap"].mean()
        ),
        "total_training_time_seconds": float(
            df["training_time_seconds"].sum()
        ),
        "architecture_comparison": {},
    }

    for column in differences.columns:
        if column.endswith("_rnn_minus_lstm"):
            values = differences[column]

            summary["architecture_comparison"][column] = {
                "mean_difference": float(values.mean()),
                "median_difference": float(values.median()),
                "positive": int((values > 0).sum()),
                "negative": int((values < 0).sum()),
                "equal": int((values == 0).sum()),
            }

    with (OUTPUT / "statistical_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 80)
    print("STATISTICAL SUMMARY")
    print("=" * 80)
    print(json.dumps(summary, indent=4))
    print("=" * 80)
    print("STATISTICAL ANALYSIS: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
