"""
Anomaly-based Detection module for Group 7.
Algorithm: Isolation Forest
- Trains once and saves the fitted pipeline.
- Reuses the saved pipeline on later runs.
- Saves prediction results to CSV.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = BASE_DIR / "artifacts"
RESULT_DIR = BASE_DIR / "results"

MODEL_PATH = ARTIFACT_DIR / "isolation_forest.joblib"
CONFIG_PATH = ARTIFACT_DIR / "anomaly_config.json"
RESULT_PATH = RESULT_DIR / "anomaly_results.csv"

FEATURE_COLUMNS = [
    "failed_login_count",
    "login_hour",
    "login_frequency",
    "unique_ip_count",
    "is_new_ip",
]

DEFAULT_CONFIG = {
    "algorithm": "IsolationForest",
    "contamination": 0.05,
    "n_estimators": 200,
    "random_state": 42,
    "features": FEATURE_COLUMNS,
    "threshold_note": "Isolation Forest predicts -1 as anomaly and 1 as normal.",
}


def _prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Convert raw login records into numeric model features."""
    df = data.copy()

    # Accept timestamp/login_time and derive hour if login_hour is absent.
    if "login_hour" not in df.columns:
        time_col = next((c for c in ("login_time", "timestamp", "time") if c in df.columns), None)
        if time_col is not None:
            parsed = pd.to_datetime(df[time_col], errors="coerce")
            df["login_hour"] = parsed.dt.hour

    # Provide safe defaults for optional columns in demo or integrated data.
    defaults = {
        "failed_login_count": 0,
        "login_hour": 12,
        "login_frequency": 1,
        "unique_ip_count": 1,
        "is_new_ip": 0,
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["is_new_ip"] = df["is_new_ip"].fillna(0).astype(float)
    return df[FEATURE_COLUMNS]


class AnomalyDetector:
    """Train/load an Isolation Forest model and detect unusual logins."""

    def __init__(self, config: Optional[dict] = None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.model: Optional[Pipeline] = None

    def train(self, login_data: pd.DataFrame) -> None:
        """Train model and persist model + configuration."""
        X = _prepare_features(login_data)
        if len(X) < 10:
            raise ValueError("Cần ít nhất 10 bản ghi đăng nhập để huấn luyện mô hình.")

        self.model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("isolation_forest", IsolationForest(
                n_estimators=int(self.config["n_estimators"]),
                contamination=float(self.config["contamination"]),
                random_state=int(self.config["random_state"]),
                n_jobs=-1,
            )),
        ])
        self.model.fit(X)

        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, MODEL_PATH)
        with CONFIG_PATH.open("w", encoding="utf-8") as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)

    def load(self) -> bool:
        """Load saved model. Returns False if no saved model exists."""
        if not MODEL_PATH.exists():
            return False

        self.model = joblib.load(MODEL_PATH)
        if CONFIG_PATH.exists():
            with CONFIG_PATH.open("r", encoding="utf-8") as f:
                saved_config = json.load(f)
            self.config = {**DEFAULT_CONFIG, **saved_config}
        return True

    def fit_or_load(self, training_data: pd.DataFrame, force_train: bool = False) -> str:
        """
        Reuse saved model by default.
        Set force_train=True only when intentionally training a new model.
        """
        if not force_train and self.load():
            return "loaded"
        self.train(training_data)
        return "trained"

    def predict(self, login_data: pd.DataFrame, save_results: bool = True) -> pd.DataFrame:
        """Predict normal/anomaly labels and anomaly scores."""
        if self.model is None and not self.load():
            raise RuntimeError("Chưa có mô hình. Hãy gọi fit_or_load() trước.")

        X = _prepare_features(login_data)
        raw_predictions = self.model.predict(X)  # -1 = anomaly, 1 = normal
        scores = self.model.decision_function(X)

        results = login_data.copy().reset_index(drop=True)
        results["anomaly_prediction"] = np.where(raw_predictions == -1, "Anomaly", "Normal")
        results["anomaly_label"] = np.where(raw_predictions == -1, 1, 0)
        results["anomaly_score"] = scores

        if save_results:
            RESULT_DIR.mkdir(parents=True, exist_ok=True)
            results.to_csv(RESULT_PATH, index=False, encoding="utf-8-sig")
        return results


def load_or_train_model(
    training_data: pd.DataFrame,
    force_train: bool = False,
) -> tuple[AnomalyDetector, str]:
    """Convenience function for dashboard integration."""
    detector = AnomalyDetector()
    status = detector.fit_or_load(training_data, force_train=force_train)
    return detector, status
