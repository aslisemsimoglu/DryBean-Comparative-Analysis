
"""Shared publication-quality visualization utilities."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


ARCHITECTURE_COLORS = {
    "RNN": "#35689A",
    "LSTM": "#D28B36",
}

CLASS_NAMES = [
    "BARBUNYA",
    "BOMBAY",
    "CALI",
    "DERMASON",
    "HOROZ",
    "SEKER",
    "SIRA",
]


def configure_style():
    """Configure consistent scientific figure styling."""

    sns.set_theme(
        context="paper",
        style="whitegrid",
        font_scale=1.2,
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.titleweight": "bold",
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    })


def save_figure(fig, directory, filename):
    """Export a figure in raster and vector formats."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    paths = []

    for extension in ("png", "pdf", "svg"):
        path = directory / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15,
        )

        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(
                f"Figure export failed: {path}"
            )

        paths.append(path)

    plt.close(fig)

    return paths
