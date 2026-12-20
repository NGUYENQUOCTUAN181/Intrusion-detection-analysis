
"""
Anomaly-based Intrusion Detection Module
Algorithm: Isolation Forest

Label convention:
    0 = Normal
    1 = Attack

Training:
    Only normal training records are used.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


FEATURE_COLUMNS = [
    "total_attempts",
    "failed_attempts",
    "successful_attempts",
    "unique_accounts",
]


def train_anomaly_detector(
    X_train_normal: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
) -> IsolationForest:
    """
    Train Isolation Forest using normal-only training data.
    """

    if not isinstance(X_train_normal, pd.DataFrame):
        raise TypeError("X_train_normal must be a pandas DataFrame.")

    if not 0.0 < contamination < 0.5:
        raise ValueError("contamination must be strictly between 0 and 0.5.")

    if X_train_normal.empty:
        raise ValueError("Normal training data cannot be empty.")

    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in X_train_normal.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing features: {missing_columns}")

    X_normal = X_train_normal[FEATURE_COLUMNS].copy()

    if X_normal.isnull().any().any():
        raise ValueError("Training data contains missing values.")

    if (X_normal < 0).any().any():
        raise ValueError("Training data contains negative values.")

    if not np.isfinite(X_normal.to_numpy()).all():
        raise ValueError("Training data contains invalid numeric values.")

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )

    model.fit(X_normal)

    return model


def detect_anomalies(
    model: IsolationForest,
    X_test: pd.DataFrame,
) -> pd.DataFrame:
    """
    Predict anomalies on test data.

    Isolation Forest:
        1  = Inlier (Normal)
       -1  = Outlier (Anomaly)

    Project convention:
        0 = Normal
        1 = Attack
    """

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")

    if X_test.empty:
        raise ValueError("Test data cannot be empty.")

    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in X_test.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing features: {missing_columns}")

    X = X_test[FEATURE_COLUMNS].copy()

    if X.isnull().any().any():
        raise ValueError("Test data contains missing values.")

    if (X < 0).any().any():
        raise ValueError("Test data contains negative values.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Test data contains invalid numeric values.")

    raw_predictions = model.predict(X)

    # Convert Isolation Forest labels to project convention.
    predictions = np.where(raw_predictions == -1, 1, 0)

    # Lower decision_function values indicate more anomalous samples.
    anomaly_scores = -model.decision_function(X)

    return pd.DataFrame(
        {
            "anomaly_prediction": predictions.astype(int),
            "anomaly_score": anomaly_scores,
        },
        index=X_test.index,
    )


def run_anomaly_detection(
    X_train_normal: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[IsolationForest, pd.DataFrame]:
    """
    Train and execute the complete anomaly detection pipeline.
    """

    model = train_anomaly_detector(X_train_normal)

    results = detect_anomalies(model, X_test)

    return model, results


if __name__ == "__main__":
    from modules.data_processor import prepare_data

    (
        X_train,
        X_train_normal,
        X_test,
        y_train,
        y_test,
        test_metadata,
    ) = prepare_data()

    model, results = run_anomaly_detection(
        X_train_normal,
        X_test,
    )

    print("ANOMALY DETECTOR: SUCCESS")
    print(f"Normal training records: {len(X_train_normal)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Predicted Normal: {(results['anomaly_prediction'] == 0).sum()}")
    print(f"Predicted Attack: {(results['anomaly_prediction'] == 1).sum()}")
    print(f"Anomaly score range: {results['anomaly_score'].min():.4f} to {results['anomaly_score'].max():.4f}")
