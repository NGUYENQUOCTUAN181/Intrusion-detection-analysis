"""
Anomaly-based Intrusion Detection Module
Algorithm: Isolation Forest

Project label convention:
    0 = Normal
    1 = Attack

The detector is trained only on normal training records supplied by
modules.data_processor.prepare_data().
"""

from pathlib import Path
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"

FEATURE_COLUMNS = [
    "total_attempts",
    "failed_attempts",
    "successful_attempts",
    "unique_accounts",
]

DEFAULT_CONTAMINATION = 0.05
DEFAULT_RANDOM_STATE = 42


def _validate_features(data: pd.DataFrame, data_name: str) -> pd.DataFrame:
    """Validate and return the four official API-contract features."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{data_name} must be a pandas DataFrame.")
    if data.empty:
        raise ValueError(f"{data_name} cannot be empty.")

    missing = [column for column in FEATURE_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"{data_name} is missing required features: {missing}")

    features = data.loc[:, FEATURE_COLUMNS].copy()

    for column in FEATURE_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="raise")

    if features.isnull().any().any():
        raise ValueError(f"{data_name} contains missing feature values.")

    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError(f"{data_name} contains non-finite feature values.")

    if (features < 0).any().any():
        raise ValueError(f"{data_name} contains negative feature values.")

    return features


def train_anomaly_detector(
    X_train_normal: pd.DataFrame,
    contamination: float = DEFAULT_CONTAMINATION,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> IsolationForest:
    """
    Train Isolation Forest on normal-only records.

    The caller must pass X_train_normal returned by prepare_data().
    Ground-truth columns are not accepted as model features.
    """
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5.")

    X_normal = _validate_features(X_train_normal, "X_train_normal")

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
    Predict anomalies for the supplied test set.

    Isolation Forest output:
        1  = inlier
       -1  = outlier

    Project output:
        0 = Normal
        1 = Attack / Anomaly
    """
    if not isinstance(model, IsolationForest):
        raise TypeError("model must be a fitted sklearn IsolationForest.")

    X = _validate_features(X_test, "X_test")
    raw_predictions = model.predict(X)
    predictions = np.where(raw_predictions == -1, 1, 0)
    anomaly_scores = -model.decision_function(X)

    return pd.DataFrame(
        {
            "anomaly_prediction": predictions.astype(int),
            "anomaly_score": anomaly_scores.astype(float),
        },
        index=X_test.index,
    )


def save_model(
    model: IsolationForest,
    model_path: Path | str | None = None,
) -> Path:
    """Persist the trained model so it does not need to be retrained."""
    destination = Path(model_path) if model_path else ARTIFACTS_DIR / "isolation_forest.joblib"
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    return destination


def load_model(
    model_path: Path | str | None = None,
) -> IsolationForest:
    """Load a previously saved Isolation Forest model."""
    source = Path(model_path) if model_path else ARTIFACTS_DIR / "isolation_forest.joblib"
    if not source.exists():
        raise FileNotFoundError(f"Saved model not found: {source}")
    model = joblib.load(source)
    if not isinstance(model, IsolationForest):
        raise TypeError("Saved artifact is not an IsolationForest model.")
    return model


def run_anomaly_detection(
    X_train_normal: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[IsolationForest, pd.DataFrame]:
    """Train the detector and predict on the same X_test supplied by the Data Processor."""
    model = train_anomaly_detector(X_train_normal)
    results = detect_anomalies(model, X_test)
    return model, results


def run_and_save() -> dict[str, Any]:
    """
    Run the official project pipeline, save model/config/results,
    and calculate evaluation metrics against y_test.
    """
    from modules.data_processor import prepare_data
    from evaluation.evaluation import evaluate_detector

    (
        _X_train,
        X_train_normal,
        X_test,
        _y_train,
        y_test,
        test_metadata,
    ) = prepare_data()

    model, predictions = run_anomaly_detection(X_train_normal, X_test)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = save_model(model)

    config = {
        "algorithm": "IsolationForest",
        "feature_columns": FEATURE_COLUMNS,
        "label_mapping": {"0": "Normal", "1": "Attack"},
        "training_data": "data/processed/train.csv",
        "training_filter": "label == 0 (Normal only)",
        "training_records": int(len(X_train_normal)),
        "testing_data": "data/processed/test.csv",
        "testing_records": int(len(X_test)),
        "contamination": DEFAULT_CONTAMINATION,
        "n_estimators": 100,
        "random_state": DEFAULT_RANDOM_STATE,
        "model_file": "artifacts/isolation_forest.joblib",
        "notes": [
            "label and attack_type are ground-truth columns and are not model features.",
            "The test set is the shared data/processed/test.csv from the project Data Processor.",
            "anomaly_score is -IsolationForest.decision_function; larger values indicate more anomalous samples."
        ],
    }
    config_path = ARTIFACTS_DIR / "anomaly_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    evaluation = evaluate_detector(
        y_test,
        predictions["anomaly_prediction"],
        detector_name="Anomaly-based (Isolation Forest)",
    )

    output = pd.concat(
        [
            test_metadata.reset_index(drop=True),
            y_test.reset_index(drop=True).rename("label"),
            predictions.reset_index(drop=True),
        ],
        axis=1,
    )
    results_path = RESULTS_DIR / "anomaly_results.csv"
    output.to_csv(results_path, index=False)

    matrix = np.asarray(evaluation["confusion_matrix"]).tolist()
    summary = {
        "detector": evaluation["detector"],
        "test_records": int(len(y_test)),
        "actual_label_counts": {
            "normal": int((np.asarray(y_test) == 0).sum()),
            "attack": int((np.asarray(y_test) == 1).sum()),
        },
        "predicted_label_counts": {
            "normal": int((predictions["anomaly_prediction"] == 0).sum()),
            "attack": int((predictions["anomaly_prediction"] == 1).sum()),
        },
        "accuracy": float(evaluation["accuracy"]),
        "precision": float(evaluation["precision"]),
        "recall": float(evaluation["recall"]),
        "f1_score": float(evaluation["f1_score"]),
        "confusion_matrix_labels": {
            "rows": ["Actual Normal", "Actual Attack"],
            "columns": ["Predicted Normal", "Predicted Attack"],
        },
        "confusion_matrix": matrix,
    }
    summary_path = RESULTS_DIR / "anomaly_evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Verify that the saved artifact can be loaded and used.
    reloaded_model = load_model(model_path)
    reload_predictions = detect_anomalies(reloaded_model, X_test)
    if not np.array_equal(
        reload_predictions["anomaly_prediction"].to_numpy(),
        predictions["anomaly_prediction"].to_numpy(),
    ):
        raise RuntimeError("Reloaded model predictions do not match original predictions.")

    return {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "results_path": str(results_path),
        "summary_path": str(summary_path),
        "metrics": summary,
    }


if __name__ == "__main__":
    output = run_and_save()
    print("ANOMALY DETECTION: SUCCESS")
    print(f"Saved model: {output['model_path']}")
    print(f"Saved config: {output['config_path']}")
    print(f"Saved predictions: {output['results_path']}")
    print(f"Saved evaluation: {output['summary_path']}")
    for metric in ("accuracy", "precision", "recall", "f1_score"):
        print(f"{metric}: {output['metrics'][metric]:.4f}")
    print("Confusion matrix:")
    print(np.asarray(output["metrics"]["confusion_matrix"]))

