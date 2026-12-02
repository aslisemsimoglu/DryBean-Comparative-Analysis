
"""Generate comparative visualizations for the factorial experiment."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualization import (
    ARCHITECTURE_COLORS,
    configure_style,
    save_figure,
    plt,
)

SOURCE = ROOT / "results/statistical_analysis"
OUTPUT = ROOT / "figures"

ARCHITECTURES = ["RNN", "LSTM"]
WINDOWS = [20, 30, 90]
DROPOUTS = [0.05, 0.20, 0.50]

RECORDS = []


def export(fig, directory, filename):
    """Export a figure and register its output files."""

    paths = save_figure(
        fig,
        OUTPUT / directory,
        filename,
    )

    RECORDS.append({
        "figure": filename,
        "files": [
            path.relative_to(ROOT).as_posix()
            for path in paths
        ],
    })

    print(f"{filename:45} | PASS", flush=True)


def plot_architecture_comparison(df):
    """Compare predictive performance across architectures."""

    metrics = [
        ("validation_macro_f1", "Validation\nMacro F1"),
        ("test_accuracy", "Test\nAccuracy"),
        ("test_macro_f1", "Test\nMacro F1"),
        ("test_balanced_accuracy", "Test Balanced\nAccuracy"),
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    positions = np.arange(len(metrics))
    width = 0.34

    for i, architecture in enumerate(ARCHITECTURES):

        subset = df[df["architecture"] == architecture]

        means = [
            subset[metric].mean() * 100
            for metric, _ in metrics
        ]

        bars = ax.bar(
            positions + (i - 0.5) * width,
            means,
            width=width,
            color=ARCHITECTURE_COLORS[architecture],
            label=architecture,
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4,
            fontsize=9,
        )

    ax.set_xticks(
        positions,
        [label for _, label in metrics],
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Performans (%)")
    ax.set_title("RNN ve LSTM Performans Karşılaştırması")
    ax.legend(loc="lower right")

    fig.tight_layout()

    export(
        fig,
        "architecture_comparison",
        "fig01_architecture_performance",
    )


def plot_factor_effect(
    df,
    factor,
    levels,
    labels,
    xlabel,
    title,
    directory,
    filename,
):
    """Visualize marginal performance across factor levels."""

    metrics = [
        ("test_accuracy", "Test Accuracy (%)"),
        ("test_macro_f1", "Test Macro F1 (%)"),
        (
            "validation_macro_f1",
            "Validation Macro F1 (%)",
        ),
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5.2),
    )

    for ax, (metric, ylabel) in zip(axes, metrics):

        for architecture in ARCHITECTURES:

            subset = df[
                df["architecture"] == architecture
            ]

            means = (
                subset.groupby(factor)[metric]
                .mean()
                .reindex(levels)
                .to_numpy() * 100
            )

            ax.plot(
                np.arange(len(levels)),
                means,
                marker="o",
                markersize=7,
                linewidth=2,
                color=ARCHITECTURE_COLORS[architecture],
                label=architecture,
            )

            for index, value in enumerate(means):
                offset = 12 if architecture == "RNN" else -16
                horizontal_offset = -15 if architecture == "RNN" else 15

                ax.annotate(
                    f"{value:.3f}",
                    (index, value),
                    xytext=(horizontal_offset, offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )

        ax.set_xticks(
            np.arange(len(levels)),
            labels,
        )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.margins(x=0.22, y=0.35)
        ax.grid(alpha=0.25)

    axes[0].legend(loc="best")

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Her nokta dokuz deneyin ortalamasıdır.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 0.93))

    export(fig, directory, filename)


def plot_heatmap(df, metric, title, filename):
    """Compare window-dropout interactions with a shared scale."""

    grouped = (
        df.groupby([
            "architecture",
            "window_size",
            "dropout",
        ])[metric]
        .mean() * 100
    )

    vmin = float(grouped.min())
    vmax = float(grouped.max())

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5.5),
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.86,
        bottom=0.15,
        top=0.82,
        wspace=0.35,
    )

    cbar_ax = fig.add_axes(
        [0.90, 0.20, 0.025, 0.58]
    )

    for index, architecture in enumerate(ARCHITECTURES):

        matrix = (
            grouped.loc[architecture]
            .unstack("dropout")
            .reindex(
                index=WINDOWS,
                columns=DROPOUTS,
            )
        )

        sns.heatmap(
            matrix,
            ax=axes[index],
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            vmin=vmin,
            vmax=vmax,
            linewidths=0.8,
            linecolor="white",
            cbar=index == 1,
            cbar_ax=cbar_ax if index == 1 else None,
            cbar_kws={"label": "Performans (%)"},
        )

        axes[index].set_title(architecture)
        axes[index].set_xlabel("Dropout oranı")
        axes[index].set_ylabel("Pencere boyutu")
        axes[index].set_xticklabels(
            ["%5", "%20", "%50"],
            rotation=0,
        )
        axes[index].set_yticklabels(
            WINDOWS,
            rotation=0,
        )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.035,
        "Her hücre üç seed ortalamasıdır. "
        "İki mimari için ortak renk ölçeği kullanılmıştır.",
        ha="center",
        fontsize=9,
    )

    export(fig, "heatmaps", filename)


def plot_seed_stability(df):
    """Display configuration means and between-seed variation."""

    grouped = (
        df.groupby([
            "architecture",
            "window_size",
            "dropout",
        ])["test_macro_f1"]
        .agg(["mean", "std"])
        .reset_index()
    )

    grouped = grouped.sort_values(
        ["architecture", "window_size", "dropout"]
    ).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11, 9))

    labels = []

    for index, row in grouped.iterrows():

        color = ARCHITECTURE_COLORS[row["architecture"]]

        ax.errorbar(
            row["mean"] * 100,
            index,
            xerr=row["std"] * 100,
            fmt="o",
            color=color,
            capsize=4,
            markersize=6,
            linewidth=1.5,
        )

        labels.append(
            f"{row['architecture']} | "
            f"W={row['window_size']} | "
            f"D=%{row['dropout'] * 100:.0f}"
        )

    ax.set_yticks(
        np.arange(len(labels)),
        labels,
    )

    ax.invert_yaxis()
    ax.set_xlabel("Test Macro F1 (%)")
    ax.set_title("Konfigürasyonların Seed Bazlı Kararlılığı")
    ax.axhline(8.5, color="#777777", linestyle="--")
    ax.grid(axis="x", alpha=0.3)

    fig.text(
        0.5,
        0.015,
        "Nokta: üç seed ortalaması | "
        "Hata çubuğu: ±1 standart sapma",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))

    export(
        fig,
        "stability",
        "fig07_seed_stability",
    )


def plot_resource_usage(
    df,
    metric,
    ylabel,
    title,
    filename,
):
    """Compare computational resource usage by window size."""

    fig, ax = plt.subplots(figsize=(9, 5.5))

    positions = np.arange(len(WINDOWS))
    width = 0.34

    for i, architecture in enumerate(ARCHITECTURES):

        subset = df[
            df["architecture"] == architecture
        ]

        means = (
            subset.groupby("window_size")[metric]
            .mean()
            .reindex(WINDOWS)
            .to_numpy()
        )

        bars = ax.bar(
            positions + (i - 0.5) * width,
            means,
            width=width,
            color=ARCHITECTURE_COLORS[architecture],
            label=architecture,
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4,
            fontsize=9,
        )

    ax.set_xticks(positions, WINDOWS)
    ax.set_xlabel("Pencere boyutu")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend()

    fig.text(
        0.5,
        0.015,
        "Her sütun dokuz deneyin ortalamasıdır.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))

    export(
        fig,
        "computational_efficiency",
        filename,
    )


def plot_generalization_gap(df):
    """Visualize validation-test differences for all runs."""

    data = df.copy()

    data["Accuracy"] = (
        data["validation_accuracy"]
        - data["test_accuracy"]
    ) * 100

    data["Macro F1"] = (
        data["validation_macro_f1"]
        - data["test_macro_f1"]
    ) * 100

    melted = data.melt(
        id_vars=["architecture"],
        value_vars=["Accuracy", "Macro F1"],
        var_name="metric",
        value_name="gap",
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.boxplot(
        data=melted,
        x="metric",
        y="gap",
        hue="architecture",
        hue_order=ARCHITECTURES,
        palette=ARCHITECTURE_COLORS,
        width=0.55,
        ax=ax,
    )

    sns.stripplot(
        data=melted,
        x="metric",
        y="gap",
        hue="architecture",
        hue_order=ARCHITECTURES,
        palette=ARCHITECTURE_COLORS,
        dodge=True,
        alpha=0.55,
        size=3,
        legend=False,
        ax=ax,
    )

    ax.axhline(
        0,
        color="#777777",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel("Performans metriği")
    ax.set_ylabel(
        "Validation − Test (yüzde puanı)"
    )
    ax.set_title("Doğrulama ve Test Performansı Arasındaki Fark")
    ax.legend(title="Mimari")

    fig.tight_layout()

    export(
        fig,
        "generalization",
        "fig10_generalization_gap",
    )


def main():
    configure_style()

    df = pd.read_csv(
        SOURCE / "all_experiment_results.csv"
    )

    if len(df) != 54:
        raise RuntimeError("Incomplete experiment inventory.")

    counts = df.groupby([
        "architecture",
        "window_size",
        "dropout",
    ]).size()

    if len(counts) != 18 or not (counts == 3).all():
        raise RuntimeError("Incomplete factorial design.")

    if df["run_id"].duplicated().any():
        raise RuntimeError("Duplicate experiment identifiers.")

    if not np.isfinite(
        df.select_dtypes(include=np.number).to_numpy()
    ).all():
        raise RuntimeError("Non-finite experimental results.")

    print("=" * 80)
    print("COMPARATIVE RESULT VISUALIZATION")
    print("=" * 80)

    plot_architecture_comparison(df)

    plot_factor_effect(
        df,
        factor="window_size",
        levels=WINDOWS,
        labels=["20", "30", "90"],
        xlabel="Pencere boyutu",
        title="Pencere Boyutunun Model Performansına Etkisi",
        directory="window_size_analysis",
        filename="fig02_window_size_effect",
    )

    plot_factor_effect(
        df,
        factor="dropout",
        levels=DROPOUTS,
        labels=["%5", "%20", "%50"],
        xlabel="Dropout oranı",
        title="Dropout Oranının Model Performansına Etkisi",
        directory="dropout_analysis",
        filename="fig03_dropout_effect",
    )

    plot_heatmap(
        df,
        "test_accuracy",
        "Test Accuracy Performans Haritası",
        "fig04_test_accuracy_heatmap",
    )

    plot_heatmap(
        df,
        "test_macro_f1",
        "Test Macro F1 Performans Haritası",
        "fig05_test_macro_f1_heatmap",
    )

    plot_heatmap(
        df,
        "validation_macro_f1",
        "Validation Macro F1 Performans Haritası",
        "fig06_validation_macro_f1_heatmap",
    )

    plot_seed_stability(df)

    plot_resource_usage(
        df,
        "training_time_seconds",
        "Eğitim süresi (saniye)",
        "Pencere Boyutuna Göre Eğitim Süresi",
        "fig08_training_time",
    )

    plot_resource_usage(
        df,
        "peak_gpu_memory_mb",
        "Tepe GPU bellek kullanımı (MiB)",
        "Pencere Boyutuna Göre GPU Bellek Kullanımı",
        "fig09_gpu_memory",
    )

    plot_generalization_gap(df)

    if len(RECORDS) != 10:
        raise RuntimeError("Unexpected figure count.")

    summary = {
        "source_experiments": len(df),
        "figures": len(RECORDS),
        "exported_files": sum(
            len(record["files"])
            for record in RECORDS
        ),
        "formats": ["png", "pdf", "svg"],
        "png_dpi": 300,
        "status": "PASS",
        "records": RECORDS,
    }

    with (
        OUTPUT / "comparative_figure_manifest.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("=" * 80)
    print("Source experiments:", len(df))
    print("Figures:", summary["figures"])
    print("Exported files:", summary["exported_files"])
    print("COMPARATIVE VISUALIZATION: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
