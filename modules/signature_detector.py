
"""
Signature-based Intrusion Detection
Project: Intrusion Detection Analysis
Version: 1.1

Detection rules:
1. Brute Force
2. Password Spraying
3. Abnormal Login Behavior
"""

import numpy as np
import pandas as pd


REQUIRED_FEATURES = [
    "total_attempts",
    "failed_attempts",
    "successful_attempts",
    "unique_accounts",
]


def detect_intrusions(data: pd.DataFrame) -> pd.DataFrame:
    """
    Detect suspicious login behavior using predefined rules.

    Args:
        data: DataFrame containing the four required features.

    Returns:
        DataFrame containing:
        - signature_prediction: 0 = Normal, 1 = Attack
        - signature_reason: Detection explanation
    """

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input data cannot be empty.")

    missing_columns = set(REQUIRED_FEATURES) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data[REQUIRED_FEATURES].isnull().any().any():
        raise ValueError("Input data contains missing values.")

    if not all(pd.api.types.is_numeric_dtype(data[col]) for col in REQUIRED_FEATURES):
        raise ValueError("Input features must contain numeric values.")

    if not np.isfinite(data[REQUIRED_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Input features contain infinite values.")

    if (data[REQUIRED_FEATURES] < 0).any().any():
        raise ValueError("Input features cannot contain negative values.")

    if (
        data["failed_attempts"] + data["successful_attempts"]
        != data["total_attempts"]
    ).any():
        raise ValueError("Login attempt counts are inconsistent.")

    total = data["total_attempts"]
    failed = data["failed_attempts"]
    successful = data["successful_attempts"]
    accounts = data["unique_accounts"]

    # Avoid division by zero.
    failure_rate = failed.div(total.where(total > 0, 1))

    # Initialize predictions.
    prediction = pd.Series(0, index=data.index, dtype=int)
    reason = pd.Series("Normal login behavior", index=data.index)

    # Rule 1: Brute Force.
    brute_force = (
        (failed >= 10)
        & (failure_rate >= 0.80)
    )

    prediction.loc[brute_force] = 1
    reason.loc[brute_force] = "Brute Force detected"

    # Rule 2: Password Spraying.
    password_spraying = (
        (accounts >= 5)
        & (failure_rate >= 0.60)
    )

    prediction.loc[password_spraying] = 1
    reason.loc[password_spraying] = "Password Spraying detected"

    # Rule 3: Abnormal Login Behavior (Version 1.1).
    abnormal_login = (
        (total >= 8)
        & (successful >= 12)
        & (accounts <= 3)
        & (~brute_force)
        & (~password_spraying)
    )

    prediction.loc[abnormal_login] = 1
    reason.loc[abnormal_login] = "Abnormal Login Behavior detected"

    return pd.DataFrame(
        {
            "signature_prediction": prediction,
            "signature_reason": reason,
        },
        index=data.index,
    )


if __name__ == "__main__":
    sample_data = pd.DataFrame(
        [
            [20, 19, 1, 1],
            [20, 16, 4, 10],
            [25, 6, 19, 1],
            [3, 0, 3, 1],
        ],
        columns=REQUIRED_FEATURES,
    )

    results = detect_intrusions(sample_data)

    print("SIGNATURE DETECTOR VERSION 1.1")
    print(
        pd.concat(
            [sample_data, results],
            axis=1
        ).to_string(index=False)
    )
