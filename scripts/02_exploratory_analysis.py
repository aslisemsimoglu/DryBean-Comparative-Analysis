
"""Generate publication-quality exploratory dataset visualizations."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
)


OUTPUT_DIR = ROOT / "figures" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.2,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = "colorblind"


def save_figure(fig, filename):
    """Export a figure in raster and vector formats."""

    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            OUTPUT_DIR / f"{filename}.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(fig)

    print(f"FIGURE GENERATED: {filename}")


def plot_class_distribution(df):
    counts = df[TARGET_COLUMN].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(10, 5.5))

    colors = sns.color_palette(PALETTE, len(counts))

    bars = ax.bar(
        counts.index,
        counts.values,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )

    for bar, count in zip(bars, counts.values):
        percentage = count / len(df) * 100

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 40,
            f"{count:,}\n({percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("Fasulye Siniflarinin Dagilimi")
    ax.set_xlabel("Fasulye sinifi")
    ax.set_ylabel("Ornek sayisi")
    ax.set_ylim(0, counts.max() * 1.2)

    sns.despine()
    save_figure(fig, "fig01_class_distribution")


def plot_correlation_matrix(df):
    correlation = df[FEATURE_COLUMNS].corr()

    fig, ax = plt.subplots(figsize=(13, 11))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7},
        ax=ax,
    )

    ax.set_title("Ozellikler Arasi Pearson Korelasyonu")

    save_figure(fig, "fig02_correlation_matrix")


def plot_feature_distributions(df):
    fig, axes = plt.subplots(
        4,
        4,
        figsize=(17, 13),
    )

    for feature, ax in zip(
        FEATURE_COLUMNS,
        axes.flatten(),
    ):
        sns.histplot(
            data=df,
            x=feature,
            bins=35,
            kde=True,
            color="#4477AA",
            ax=ax,
        )

        ax.set_title(feature)
        ax.set_xlabel("")
        ax.set_ylabel("Frekans")

    fig.suptitle(
        "Sayisal Ozelliklerin Dagilimlari",
        fontsize=17,
        fontweight="bold",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.96))

    save_figure(fig, "fig03_feature_distributions")


def plot_feature_boxplots(df):
    standardized = StandardScaler().fit_transform(
        df[FEATURE_COLUMNS]
    )

    standardized_df = pd.DataFrame(
        standardized,
        columns=FEATURE_COLUMNS,
    )

    fig, ax = plt.subplots(figsize=(14, 7))

    sns.boxplot(
        data=standardized_df,
        orient="h",
        color="#66A5AD",
        showfliers=True,
        fliersize=1.5,
        ax=ax,
    )

    ax.set_title(
        "Standartlastirilmis Ozelliklerin Kutu Grafikleri"
    )
    ax.set_xlabel("Standartlastirilmis deger")
    ax.set_ylabel("Ozellik")

    save_figure(fig, "fig04_standardized_boxplots")


def plot_pca_projection(df):
    scaler = StandardScaler()

    features = scaler.fit_transform(
        df[FEATURE_COLUMNS]
    )

    pca = PCA(n_components=2)

    transformed = pca.fit_transform(features)

    projection = pd.DataFrame(
        transformed,
        columns=["PC1", "PC2"],
    )

    projection[TARGET_COLUMN] = (
        df[TARGET_COLUMN].to_numpy()
    )

    variance = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.scatterplot(
        data=projection,
        x="PC1",
        y="PC2",
        hue=TARGET_COLUMN,
        palette=PALETTE,
        alpha=0.55,
        s=15,
        linewidth=0,
        ax=ax,
    )

    ax.set_title("PCA ile Iki Boyutlu Veri Gosterimi")

    ax.set_xlabel(
        f"Birinci temel bilesen ({variance[0]:.2f}%)"
    )

    ax.set_ylabel(
        f"Ikinci temel bilesen ({variance[1]:.2f}%)"
    )

    ax.legend(
        title="Sinif",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    save_figure(fig, "fig05_pca_projection")

    print(
        "PCA EXPLAINED VARIANCE: "
        f"{variance.sum():.4f}%"
    )


def plot_class_feature_profiles(df):
    scaler = StandardScaler()

    standardized = pd.DataFrame(
        scaler.fit_transform(df[FEATURE_COLUMNS]),
        columns=FEATURE_COLUMNS,
    )

    standardized[TARGET_COLUMN] = (
        df[TARGET_COLUMN].to_numpy()
    )

    profiles = standardized.groupby(
        TARGET_COLUMN
    )[FEATURE_COLUMNS].mean()

    fig, ax = plt.subplots(figsize=(15, 5.5))

    sns.heatmap(
        profiles,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        annot_kws={"size": 8},
        ax=ax,
    )

    ax.set_title(
        "Siniflara Gore Ortalama Ozellik Profilleri"
    )

    ax.set_xlabel("Ozellik")
    ax.set_ylabel("Fasulye sinifi")

    save_figure(fig, "fig06_class_feature_profiles")


def plot_data_quality(df):
    duplicate_count = int(df.duplicated().sum())
    unique_count = len(df) - duplicate_count

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.pie(
        [unique_count, duplicate_count],
        labels=["Benzersiz kayitlar", "Tekrarlanan kayitlar"],
        colors=["#4477AA", "#CC6677"],
        autopct="%1.2f%%",
        startangle=90,
        wedgeprops={
            "width": 0.4,
            "edgecolor": "white",
        },
        pctdistance=0.8,
    )

    ax.text(
        0,
        0,
        f"{len(df):,}\nToplam kayit",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_title("Veri Seti Kayit Butunlugu")

    save_figure(fig, "fig07_data_quality")


def main():
    df = load_dataset()

    print("=" * 65)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    plot_class_distribution(df)
    plot_correlation_matrix(df)
    plot_feature_distributions(df)
    plot_feature_boxplots(df)
    plot_pca_projection(df)
    plot_class_feature_profiles(df)
    plot_data_quality(df)

    print("=" * 65)
    print("EDA: COMPLETED")
    print(f"OUTPUT DIRECTORY: {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
