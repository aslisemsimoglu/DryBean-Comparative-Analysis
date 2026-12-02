
"""Generate learning curves for all experimental configurations."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualization import (
    configure_style,
    save_figure,
    plt,
)


HISTORY_DIR = ROOT / "results/training_history"
OUTPUT_DIR = ROOT / "figures/training"


def load_histories(architecture, window, dropout, seeds):
    """Load learning histories for matched random seeds."""

    histories = []

    for seed in seeds:
        run_id = (
            f"{architecture.lower()}"
            f"_w{window}"
            f"_d{int(round(dropout * 100)):02d}"
            f"_s{seed}"
        )

        path = HISTORY_DIR / f"{run_id}.csv"

        history = pd.read_csv(path)
        history["seed"] = seed

        histories.append(history)

    return pd.concat(histories, ignore_index=True)


def draw_metric(
    ax,
    history,
    metric,
    label,
    color,
    scale=1.0,
):
    """Plot individual runs and aggregate learning dynamics."""

    pivot = history.pivot(
        index="epoch",
        columns="seed",
        values=metric,
    ).sort_index()

    epochs = pivot.index.to_numpy()

    values = pivot.to_numpy() * scale

    mean = values.mean(axis=1)
    std = values.std(axis=1, ddof=1)

    for index in range(values.shape[1]):
        ax.plot(
            epochs,
            values[:, index],
            color=color,
            alpha=0.16,
            linewidth=0.8,
        )

    ax.fill_between(
        epochs,
        mean - std,
        mean + std,
        color=color,
        alpha=0.15,
    )

    ax.plot(
        epochs,
        mean,
        color=color,
        linewidth=2.0,
        label=label,
    )


def make_plot(
    history,
    architecture,
    window,
    dropout,
    plot_type,
):
    """Create a learning curve for a single configuration."""

    fig, ax = plt.subplots(figsize=(9, 5.5))

    if plot_type == "loss":

        draw_metric(
            ax,
            history,
            "train_loss",
            "Eğitim",
            "#35689A",
        )

        draw_metric(
            ax,
            history,
            "validation_loss",
            "Doğrulama",
            "#D28B36",
        )

        ax.set_ylabel("Cross-Entropy Loss")
        title = "Eğitim ve Doğrulama Kayıp Eğrileri"

    elif plot_type == "accuracy":

        draw_metric(
            ax,
            history,
            "train_accuracy",
            "Eğitim",
            "#35689A",
            scale=100,
        )

        draw_metric(
            ax,
            history,
            "validation_accuracy",
            "Doğrulama",
            "#D28B36",
            scale=100,
        )

        ax.set_ylabel("Doğruluk (%)")
        title = "Eğitim ve Doğrulama Doğruluk Eğrileri"

    elif plot_type == "macro_f1":

        draw_metric(
            ax,
            history,
            "validation_macro_f1",
            "Doğrulama Macro F1",
            "#26866B",
            scale=100,
        )

        ax.set_ylabel("Macro F1 (%)")
        title = "Doğrulama Macro F1 Eğrisi"

    else:
        raise ValueError(f"Unknown plot type: {plot_type}")

    ax.set_title(
        f"{title}\n"
        f"{architecture} | "
        f"Pencere: {window} | "
        f"Dropout: %{dropout * 100:.0f}",
        pad=14,
    )

    ax.set_xlabel("Epoch")
    ax.set_xlim(1, history["epoch"].max())

    ax.legend(loc="best", frameon=True)

    ax.grid(alpha=0.25)

    fig.text(
        0.5,
        0.015,
        "Kalın çizgi: üç tekrarın ortalaması | "
        "Gölge: ±1 standart sapma | "
        "İnce çizgiler: bağımsız tekrarlar",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(rect=(0, 0.045, 1, 1))

    filename = (
        f"{architecture.lower()}"
        f"_w{window}"
        f"_d{int(round(dropout * 100)):02d}"
        f"_{plot_type}"
    )

    return save_figure(
        fig,
        OUTPUT_DIR / plot_type,
        filename,
    )


def main():
    configure_style()

    with (ROOT / "configs/experiment.yaml").open(
        "r", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    seeds = config["training"]["seeds"]
    epochs = config["training"]["epochs"]

    combinations = list(itertools.product(
        config["model"]["architectures"],
        config["window"]["sizes"],
        config["model"]["dropout_rates"],
    ))

    records = []

    print("=" * 80)
    print("TRAINING CURVE GENERATION")
    print("=" * 80)

    for architecture, window, dropout in combinations:

        history = load_histories(
            architecture,
            window,
            dropout,
            seeds,
        )

        if len(history) != len(seeds) * epochs:
            raise RuntimeError("Incomplete learning history.")

        if not np.isfinite(
            history.select_dtypes(
                include=np.number
            ).to_numpy()
        ).all():
            raise RuntimeError("Non-finite learning history.")

        for seed, group in history.groupby("seed"):
            if not np.array_equal(
                group["epoch"].to_numpy(),
                np.arange(1, epochs + 1),
            ):
                raise RuntimeError(
                    f"Invalid epoch sequence: {seed}"
                )

        for plot_type in (
            "loss",
            "accuracy",
            "macro_f1",
        ):
            paths = make_plot(
                history,
                architecture,
                window,
                dropout,
                plot_type,
            )

            records.append({
                "architecture": architecture,
                "window_size": window,
                "dropout": dropout,
                "plot_type": plot_type,
                "files": [
                    path.relative_to(ROOT).as_posix()
                    for path in paths
                ],
            })

            print(
                f"{architecture:4} | "
                f"W={window:2} | "
                f"D={dropout:.2f} | "
                f"{plot_type:10} | PASS"
            )

    if len(records) != 54:
        raise RuntimeError("Unexpected figure count.")

    summary = {
        "configurations": len(combinations),
        "figures": len(records),
        "exported_files": sum(
            len(record["files"])
            for record in records
        ),
        "formats": ["png", "pdf", "svg"],
        "png_dpi": 300,
        "status": "PASS",
        "records": records,
    }

    with (
        OUTPUT_DIR / "training_figure_manifest.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("=" * 80)
    print("Configurations:", len(combinations))
    print("Figures:", summary["figures"])
    print("Exported files:", summary["exported_files"])
    print("TRAINING CURVE GENERATION: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
