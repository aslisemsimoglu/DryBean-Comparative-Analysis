
"""Data loading and integrity verification for the Dry Bean dataset."""

from pathlib import Path
import hashlib

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "Dry_Bean_Dataset"

DATASET_PATH = DATASET_DIR / "Dry_Bean_Dataset.xlsx"

TARGET_COLUMN = "Class"

EXPECTED_SHA256 = (
    "8cde5fe95c644a7809b7113f88c41ea9c141f8572859b3accc37df0acc6e4b56"
)

FEATURE_COLUMNS = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]

EXPECTED_CLASSES = [
    "BARBUNYA",
    "BOMBAY",
    "CALI",
    "DERMASON",
    "HOROZ",
    "SEKER",
    "SIRA",
]


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def load_dataset() -> pd.DataFrame:
    """Load and validate the original dataset."""

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    actual_hash = calculate_sha256(DATASET_PATH)

    if actual_hash != EXPECTED_SHA256:
        raise ValueError("Dataset SHA-256 verification failed.")

    df = pd.read_excel(
        DATASET_PATH,
        engine="openpyxl",
    )

    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    if list(df.columns) != expected_columns:
        raise ValueError(
            f"Unexpected dataset columns: {df.columns.tolist()}"
        )

    if df.shape != (13611, 17):
        raise ValueError(f"Unexpected dataset shape: {df.shape}")

    if sorted(df[TARGET_COLUMN].unique()) != EXPECTED_CLASSES:
        raise ValueError("Unexpected class labels.")

    return df
