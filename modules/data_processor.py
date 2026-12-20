
"""
Data Processor
Project: Intrusion Detection Analysis
Version: 1.0
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"

# Model features: ground-truth columns are intentionally excluded.
FEATURE_COLUMNS = [
    "total_attempts",
    "failed_attempts",
    "successful_attempts",
    "unique_accounts",
]

TARGET_COLUMN = "label"

METADATA_COLUMNS = [
    "timestamp",
    "source_ip",
    "attack_type",
]

REQUIRED_COLUMNS = (
    FEATURE_COLUMNS
    + [TARGET_COLUMN]
    + METADATA_COLUMNS
)


def load_datasets():
    """Load the official training and testing datasets."""
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Missing file: {TRAIN_FILE}")

    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Missing file: {TEST_FILE}")

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    return train_df, test_df


def validate_dataset(df, dataset_name="dataset"):
    """Validate required columns and basic data integrity."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{dataset_name} must be a pandas DataFrame.")

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError(
            f"{dataset_name} contains missing values."
        )

    if pd.api.types.is_bool_dtype(df[TARGET_COLUMN]):
        raise ValueError(f"{dataset_name} label must be integer, not boolean.")

    if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        raise ValueError(f"{dataset_name} label must be numeric.")

    feature_columns = df[FEATURE_COLUMNS]
    if not all(pd.api.types.is_numeric_dtype(feature_columns[col]) for col in FEATURE_COLUMNS):
        raise ValueError(f"{dataset_name} feature columns must be numeric.")

    if not np.isfinite(feature_columns.to_numpy(dtype=float)).all():
        raise ValueError(f"{dataset_name} contains infinite feature values.")

    if (feature_columns < 0).any().any():
        raise ValueError(f"{dataset_name} contains negative feature values.")

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(
            f"{dataset_name} contains invalid labels."
        )

    attempts_valid = (
        df["failed_attempts"] + df["successful_attempts"]
        == df["total_attempts"]
    )

    if not attempts_valid.all():
        raise ValueError(
            f"{dataset_name} contains inconsistent attempt counts."
        )

    return True


def prepare_data():
    """
    Load and prepare model inputs.

    Returns:
        X_train: All training features.
        X_train_normal: Normal-only training features.
        X_test: Testing features.
        y_train: Training ground-truth labels.
        y_test: Testing ground-truth labels.
        test_metadata: Metadata for evaluation and dashboard.
    """
    train_df, test_df = load_datasets()

    validate_dataset(train_df, "Training dataset")
    validate_dataset(test_df, "Testing dataset")

    X_train = train_df[FEATURE_COLUMNS].copy()
    X_test = test_df[FEATURE_COLUMNS].copy()

    y_train = train_df[TARGET_COLUMN].copy()
    y_test = test_df[TARGET_COLUMN].copy()

    # Isolation Forest will be trained on normal records only.
    X_train_normal = X_train[y_train == 0].copy()

    test_metadata = test_df[METADATA_COLUMNS].copy()

    return (
        X_train,
        X_train_normal,
        X_test,
        y_train,
        y_test,
        test_metadata,
    )


if __name__ == "__main__":
    (
        X_train,
        X_train_normal,
        X_test,
        y_train,
        y_test,
        test_metadata,
    ) = prepare_data()

    print("DATA PROCESSOR: SUCCESS")
    print(f"Training records: {len(X_train)}")
    print(f"Normal training records: {len(X_train_normal)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Training features: {X_train.columns.tolist()}")
    print(f"Testing labels: {y_test.value_counts().to_dict()}")
    print(f"Test metadata records: {len(test_metadata)}")
