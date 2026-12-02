
"""Generate class-level evaluation figures for all configurations."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualization import (
    CLASS_NAMES,
    configure_style,
    save_figure,
    plt,
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

LABELS = np.arange(len(CLASS_NAMES))

COLORS = [
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#66CCEE",
    "#AA3377",
    "#888888",
]

RECORDS = []


def export(fig, directory, filename):
    """Export and register a classification figure."""

    paths = save_figure(
        fig,
        FIGURES / directory,
        filename,
    )

    RECORDS.append({
        "figure": filename,
        "files": [
            path.relative_to(ROOT).as_posix()
            for path in paths
        ],
    })

    print(f"{filename:40} | PASS", flush=True)


def configuration_id(architecture, window, dropout):
    """Construct a configuration identifier."""

    return (
        f"{architecture.lower()}"
        f"_w{window}"
        f"_d{int(round(dropout * 100)):02d}"
    )


def load_predictions(config_id, seeds):
    """Load and validate predictions for matched test samples."""

    predictions = []

    reference_indices = None
    reference_labels = None

    for seed in seeds:

        path = (
            RESULTS / "predictions"
            / f"{config_id}_s{seed}.csv"
        )

        df = pd.read_csv(path)

        indices = df["sample_index"].to_numpy()
        y_true = df["y_true"].to_numpy()
        y_pred = df["y_pred"].to_numpy()

        probabilities = df[
            [
                f"probability_{i}"
                for i in LABELS
            ]
        ].to_numpy()

        if len(df) != 2709:
            raise RuntimeError(
                f"Invalid test sample count: {path}"
            )

        if not np.isfinite(probabilities).all():
            raise RuntimeError(
                f"Non-finite probabilities: {path}"
            )

        if not np.array_equal(
            probabilities.argmax(axis=1),
            y_pred,
        ):
            raise RuntimeError(
                f"Prediction mismatch: {path}"
            )

        if reference_indices is None:
            reference_indices = indices
            reference_labels = y_true
        else:
            if not np.array_equal(
                reference_indices, indices
            ):
                raise RuntimeError(
                    "Test sample identity mismatch."
                )

            if not np.array_equal(
                reference_labels, y_true
            ):
                raise RuntimeError(
                    "Test label mismatch."
                )

        predictions.append({
            "seed": seed,
            "y_true": y_true,
            "y_pred": y_pred,
            "probabilities": probabilities,
        })

    return predictions


def plot_confusion_matrices(
    predictions,
    config_id,
    title,
):
    """Plot mean raw and normalized confusion matrices."""

    matrices = np.stack([
        confusion_matrix(
            item["y_true"],
            item["y_pred"],
            labels=LABELS,
        )
        for item in predictions
    ])

    mean_counts = matrices.mean(axis=0)

    normalized = (
        matrices
        / matrices.sum(axis=2, keepdims=True)
        * 100
    )

    mean_normalized = normalized.mean(axis=0)

    if not np.allclose(
        mean_normalized.sum(axis=1),
        100,
    ):
        raise RuntimeError(
            "Confusion matrix normalization failed."
        )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6.5),
    )

    sns.heatmap(
        mean_counts,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        cbar_kws={"label": "Ortalama örnek sayısı"},
        ax=axes[0],
    )

    sns.heatmap(
        mean_normalized,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        cbar_kws={"label": "Oran (%)"},
        ax=axes[1],
    )

    axes[0].set_title("Ortalama Karışıklık Matrisi")
    axes[1].set_title("Normalize Karışıklık Matrisi (%)")

    for ax in axes:
        ax.set_xlabel("Tahmin edilen sınıf")
        ax.set_ylabel("Gerçek sınıf")

        ax.tick_params(
            axis="x",
            labelrotation=45,
        )

        ax.tick_params(
            axis="y",
            labelrotation=0,
        )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Üç bağımsız eğitim tekrarının ortalaması | "
        "Normalizasyon gerçek sınıf bazındadır.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=(0, 0.04, 1, 0.94)
    )

    export(
        fig,
        "confusion_matrices",
        f"{config_id}_confusion_matrix",
    )

    return mean_counts, mean_normalized


def plot_roc_curves(
    predictions,
    config_id,
    title,
):
    """Plot seed-averaged one-vs-rest ROC curves."""

    fig, ax = plt.subplots(figsize=(9, 7))

    fpr_grid = np.linspace(0, 1, 1001)

    class_auc_values = []

    for class_id, class_name in enumerate(CLASS_NAMES):

        interpolated_curves = []
        auc_values = []

        for item in predictions:

            binary_labels = (
                item["y_true"] == class_id
            ).astype(int)

            fpr, tpr, _ = roc_curve(
                binary_labels,
                item["probabilities"][:, class_id],
            )

            auc_values.append(
                auc(fpr, tpr)
            )

            interpolated = np.interp(
                fpr_grid,
                fpr,
                tpr,
            )

            interpolated[0] = 0.0
            interpolated[-1] = 1.0

            interpolated_curves.append(
                interpolated
            )

        mean_tpr = np.mean(
            interpolated_curves,
            axis=0,
        )

        mean_auc = float(np.mean(auc_values))

        std_auc = float(
            np.std(auc_values, ddof=1)
        )

        class_auc_values.append(auc_values)

        ax.plot(
            fpr_grid,
            mean_tpr,
            color=COLORS[class_id],
            linewidth=1.8,
            label=(
                f"{class_name}: "
                f"{mean_auc:.4f} ± {std_auc:.4f}"
            ),
        )

    macro_auc = float(
        np.mean(class_auc_values)
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#999999",
        linewidth=1,
        label="Rastgele sınıflandırıcı",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.set_xlabel("Yanlış Pozitif Oranı (FPR)")
    ax.set_ylabel("Doğru Pozitif Oranı (TPR)")

    ax.set_title(
        f"Çok Sınıflı ROC Eğrileri\n{title}\n"
        f"Ortalama Macro AUC: {macro_auc:.4f}"
    )

    ax.legend(
        loc="lower right",
        frameon=True,
        fontsize=9,
    )

    fig.text(
        0.5,
        0.015,
        "One-vs-Rest ROC | "
        "AUC: üç seed ortalaması ± standart sapma",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=(0, 0.04, 1, 1)
    )

    export(
        fig,
        "roc",
        f"{config_id}_roc",
    )


def compute_class_metrics(predictions, config_id):
    """Compute per-class metrics independently for each seed."""

    rows = []

    for item in predictions:

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                item["y_true"],
                item["y_pred"],
                labels=LABELS,
                zero_division=0,
            )
        )

        for class_id, class_name in enumerate(CLASS_NAMES):

            rows.append({
                "configuration": config_id,
                "seed": item["seed"],
                "class": class_name,
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(f1[class_id]),
                "support": int(support[class_id]),
            })

    return rows


def plot_selected_class_performance(df, selected_id):
    """Visualize per-class performance of the selected configuration."""

    subset = df[
        df["configuration"] == selected_id
    ]

    grouped = (
        subset.groupby("class")[
            ["precision", "recall", "f1"]
        ]
        .mean()
        .reindex(CLASS_NAMES)
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    positions = np.arange(len(CLASS_NAMES))
    width = 0.24

    metric_specs = [
        ("precision", "Precision", "#35689A"),
        ("recall", "Recall", "#D28B36"),
        ("f1", "F1", "#26866B"),
    ]

    for index, (metric, label, color) in enumerate(
        metric_specs
    ):

        bars = ax.bar(
            positions + (index - 1) * width,
            grouped[metric].to_numpy() * 100,
            width=width,
            color=color,
            label=label,
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(
        positions,
        CLASS_NAMES,
    )

    ax.set_ylim(0, 108)
    ax.set_ylabel("Performans (%)")

    ax.set_title(
        "Seçilen Konfigürasyonun Sınıf Bazlı Performansı\n"
        f"{selected_id.upper()}"
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        frameon=False,
    )

    fig.text(
        0.5,
        0.015,
        "Her sütun üç bağımsız eğitim tekrarının ortalamasıdır.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=(0, 0.08, 1, 1)
    )

    export(
        fig,
        "class_performance",
        "fig_selected_class_performance",
    )


def main():
    configure_style()

    with (
        ROOT / "configs/experiment.yaml"
    ).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    analysis = RESULTS / "statistical_analysis"

    with (
        analysis / "selected_configuration.json"
    ).open("r", encoding="utf-8") as file:
        selected = json.load(file)

    selected_id = configuration_id(
        selected["architecture"],
        int(selected["window_size"]),
        float(selected["dropout"]),
    )

    seeds = config["training"]["seeds"]

    combinations = list(itertools.product(
        config["model"]["architectures"],
        config["window"]["sizes"],
        config["model"]["dropout_rates"],
    ))

    output = RESULTS / "class_analysis"
    output.mkdir(parents=True, exist_ok=True)

    all_class_metrics = []

    print("=" * 80)
    print("CLASSIFICATION RESULT VISUALIZATION")
    print("=" * 80)

    for architecture, window, dropout in combinations:

        config_id = configuration_id(
            architecture,
            window,
            dropout,
        )

        title = (
            f"{architecture} | "
            f"Pencere: {window} | "
            f"Dropout: %{dropout * 100:.0f}"
        )

        predictions = load_predictions(
            config_id,
            seeds,
        )

        counts, normalized = plot_confusion_matrices(
            predictions,
            config_id,
            title,
        )

        plot_roc_curves(
            predictions,
            config_id,
            title,
        )

        pd.DataFrame(
            counts,
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        ).to_csv(
            output / f"{config_id}_confusion_counts.csv"
        )

        pd.DataFrame(
            normalized,
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        ).to_csv(
            output / f"{config_id}_confusion_normalized.csv"
        )

        all_class_metrics.extend(
            compute_class_metrics(
                predictions,
                config_id,
            )
        )

    df = pd.DataFrame(all_class_metrics)

    if len(df) != 378:
        raise RuntimeError(
            "Unexpected class metric inventory."
        )

    df.to_csv(
        output / "all_class_metrics.csv",
        index=False,
    )

    summary = (
        df.groupby(["configuration", "class"])[
            ["precision", "recall", "f1"]
        ]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        output / "class_metrics_summary.csv",
        index=False,
    )

    selected_summary = summary[
        summary["configuration"] == selected_id
    ]

    selected_summary.to_csv(
        output / "selected_class_metrics.csv",
        index=False,
    )

    plot_selected_class_performance(
        df,
        selected_id,
    )

    if len(RECORDS) != 37:
        raise RuntimeError("Unexpected figure count.")

    manifest = {
        "configurations": len(combinations),
        "source_experiments": 54,
        "class_metric_records": len(df),
        "selected_configuration": selected_id,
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
        FIGURES / "classification_figure_manifest.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("\nSELECTED CONFIGURATION CLASS METRICS")

    print(
        selected_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("=" * 80)
    print("Configurations:", len(combinations))
    print("Class metric records:", len(df))
    print("Figures:", len(RECORDS))
    print("Exported files:", manifest["exported_files"])
    print("CLASSIFICATION VISUALIZATION: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
