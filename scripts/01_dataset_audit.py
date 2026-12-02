
"""Generate a reproducible dataset integrity and quality audit."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import (
    DATASET_PATH,
    DATASET_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    calculate_sha256,
    load_dataset,
)


def main():
    output_dir = ROOT / "results" / "dataset_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    features = df[FEATURE_COLUMNS]
    labels = df[TARGET_COLUMN]

    class_counts = labels.value_counts().sort_index()

    arff_path = DATASET_DIR / "Dry_Bean_Dataset.arff"
    arff_data, _ = arff.loadarff(arff_path)
    arff_df = pd.DataFrame(arff_data)

    arff_df[TARGET_COLUMN] = arff_df[TARGET_COLUMN].str.decode(
        "utf-8"
    )

    arff_consistency = {
        "shape_match": bool(df.shape == arff_df.shape),
        "columns_match": bool(
            df.columns.tolist() == arff_df.columns.tolist()
        ),
        "labels_match": bool(
            np.array_equal(
                labels.to_numpy(),
                arff_df[TARGET_COLUMN].to_numpy(),
            )
        ),
        "features_match": bool(
            np.allclose(
                features.to_numpy(),
                arff_df[FEATURE_COLUMNS].to_numpy(),
                rtol=1e-5,
                atol=1e-8,
                equal_nan=True,
            )
        ),
    }

    audit = {
        "dataset": "Dry Bean Dataset",
        "source": (
            "https://www.kaggle.com/datasets/"
            "muratkokludataset/dry-bean-dataset"
        ),
        "sha256": calculate_sha256(DATASET_PATH),
        "samples": int(len(df)),
        "features": len(FEATURE_COLUMNS),
        "classes": int(labels.nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "infinite_values": int(
            np.isinf(features.to_numpy(dtype=float)).sum()
        ),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(
            features.duplicated().sum()
        ),
        "class_distribution": {
            str(label): int(count)
            for label, count in class_counts.items()
        },
        "arff_consistency": arff_consistency,
    }

    with (output_dir / "dataset_audit.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(audit, file, indent=4)

    features.describe().T.to_csv(
        output_dir / "descriptive_statistics.csv"
    )

    pd.DataFrame({
        "Class": class_counts.index,
        "Count": class_counts.values,
        "Percentage": (
            class_counts.values / len(df) * 100
        ),
    }).to_csv(
        output_dir / "class_distribution.csv",
        index=False,
    )

    pd.DataFrame({
        "Feature": df.columns,
        "DataType": df.dtypes.astype(str).values,
        "MissingValues": df.isna().sum().values,
        "UniqueValues": df.nunique().values,
    }).to_csv(
        output_dir / "feature_metadata.csv",
        index=False,
    )

    print("=" * 65)
    print("DRY BEAN DATASET AUDIT")
    print("=" * 65)
    print(json.dumps(audit, indent=4))
    print("=" * 65)
    print("DATASET AUDIT: COMPLETED")


if __name__ == "__main__":
    main()
