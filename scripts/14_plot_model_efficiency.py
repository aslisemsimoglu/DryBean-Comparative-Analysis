
"""Visualize predictive performance and computational efficiency."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualization import (
    ARCHITECTURE_COLORS,
    configure_style,
    save_figure,
    plt,
)


SOURCE = (
    ROOT / "results/statistical_analysis"
    / "all_experiment_results.csv"
)

OUTPUT = ROOT / "figures/computational_efficiency"


def main():
    configure_style()

    df = pd.read_csv(SOURCE)

    required_columns = [
        "architecture",
        "parameter_count",
        "test_accuracy",
        "test_macro_f1",
        "training_time_seconds",
        "peak_gpu_memory_mb",
    ]

    if not set(required_columns).issubset(df.columns):
        raise RuntimeError("Missing required efficiency metrics.")

    if len(df) != 54:
        raise RuntimeError("Incomplete experiment inventory.")

    if not np.isfinite(
        df[required_columns[1:]].to_numpy()
    ).all():
        raise RuntimeError("Non-finite efficiency metrics.")

    if set(df["architecture"]) != {"RNN", "LSTM"}:
        raise RuntimeError("Unexpected architecture inventory.")

    summary = (
        df.groupby("architecture")
        .agg(
            experiments=("architecture", "size"),
            parameter_count=("parameter_count", "first"),
            parameter_variants=("parameter_count", "nunique"),
            test_accuracy_mean=("test_accuracy", "mean"),
            test_macro_f1_mean=("test_macro_f1", "mean"),
            test_macro_f1_std=("test_macro_f1", "std"),
            training_time_mean=("training_time_seconds", "mean"),
            gpu_memory_mean=("peak_gpu_memory_mb", "mean"),
        )
        .reindex(["RNN", "LSTM"])
    )

    if not (summary["experiments"] == 27).all():
        raise RuntimeError("Unbalanced architecture inventory.")

    if not (summary["parameter_variants"] == 1).all():
        raise RuntimeError("Inconsistent parameter counts.")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9),
    )

    specifications = [
        (
            "parameter_count",
            "Eğitilebilir Parametre Sayısı",
            "Parametre sayısı",
            1.0,
            "%.0f",
        ),
        (
            "test_macro_f1_mean",
            "Ortalama Test Macro F1",
            "Macro F1 (%)",
            100.0,
            "%.3f",
        ),
        (
            "training_time_mean",
            "Ortalama Eğitim Süresi",
            "Süre (saniye)",
            1.0,
            "%.2f",
        ),
        (
            "gpu_memory_mean",
            "Ortalama Tepe GPU Bellek Kullanımı",
            "Bellek (MiB)",
            1.0,
            "%.2f",
        ),
    ]

    architectures = ["RNN", "LSTM"]

    colors = [
        ARCHITECTURE_COLORS[name]
        for name in architectures
    ]

    for ax, specification in zip(
        axes.flat, specifications
    ):
        metric, title, ylabel, scale, fmt = specification

        values = (
            summary[metric].to_numpy() * scale
        )

        bars = ax.bar(
            architectures,
            values,
            color=colors,
            width=0.55,
        )

        ax.bar_label(
            bars,
            fmt=fmt,
            padding=5,
            fontsize=11,
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values) * 1.18)
        ax.grid(axis="y", alpha=0.25)

        if metric == "test_macro_f1_mean":
            ax.set_ylim(0, 110)

    fig.suptitle(
        "Model Karmaşıklığı ve Hesaplama Verimliliği",
        fontsize=16,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Her mimari 27 deney ile temsil edilmektedir. "
        "Parametre sayıları mimari bazında sabittir.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=(0, 0.04, 1, 0.94)
    )

    paths = save_figure(
        fig,
        OUTPUT,
        "fig11_model_efficiency",
    )

    summary = summary.drop(
        columns=["parameter_variants"]
    )

    summary.to_csv(
        ROOT / "results/statistical_analysis"
        / "model_efficiency_summary.csv"
    )

    rnn = summary.loc["RNN"]
    lstm = summary.loc["LSTM"]

    report = {
        "source_experiments": len(df),
        "rnn_parameter_count": int(
            rnn["parameter_count"]
        ),
        "lstm_parameter_count": int(
            lstm["parameter_count"]
        ),
        "parameter_reduction_percent": float(
            (
                1 - rnn["parameter_count"]
                / lstm["parameter_count"]
            ) * 100
        ),
        "lstm_to_rnn_parameter_ratio": float(
            lstm["parameter_count"]
            / rnn["parameter_count"]
        ),
        "lstm_to_rnn_training_time_ratio": float(
            lstm["training_time_mean"]
            / rnn["training_time_mean"]
        ),
        "lstm_to_rnn_gpu_memory_ratio": float(
            lstm["gpu_memory_mean"]
            / rnn["gpu_memory_mean"]
        ),
        "rnn_minus_lstm_macro_f1_pp": float(
            (
                rnn["test_macro_f1_mean"]
                - lstm["test_macro_f1_mean"]
            ) * 100
        ),
        "figures": 1,
        "exported_files": len(paths),
        "files": [
            path.relative_to(ROOT).as_posix()
            for path in paths
        ],
        "status": "PASS",
    }

    with (
        ROOT / "results/statistical_analysis"
        / "model_efficiency_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("=" * 80)
    print("MODEL EFFICIENCY ANALYSIS")
    print("=" * 80)

    print(summary.to_string())

    print(json.dumps(report, indent=4))

    print("=" * 80)
    print("MODEL EFFICIENCY VISUALIZATION: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
