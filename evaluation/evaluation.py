
"""
Evaluation Module
Intrusion Detection Analysis

Label convention:
    0 = Normal
    1 = Attack
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate_detector(
    y_test,
    predictions,
    detector_name: str = "Detector",
) -> dict[str, Any]:
    """
    Evaluate predictions against ground-truth labels.

    This function does not train or modify any detector.
    """

    if pd.api.types.is_bool_dtype(np.asarray(y_test).dtype) or pd.api.types.is_bool_dtype(
        np.asarray(predictions).dtype
    ):
        raise ValueError("y_test and predictions must not contain boolean values.")

    y_true = np.asarray(y_test)
    y_pred = np.asarray(predictions)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_test and predictions must be one-dimensional.")

    if len(y_true) != len(y_pred):
        raise ValueError("y_test and predictions must have equal lengths.")

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_test must contain only labels 0 and 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Predictions must contain only labels 0 and 1.")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )
    tn, fp, fn, tp = [int(value) for value in cm.ravel()]
    actual_normal = tn + fp
    actual_attack = tp + fn

    metrics = {
        "detector": detector_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": float(fp / actual_normal) if actual_normal > 0 else 0.0,
        "fnr": float(fn / actual_attack) if actual_attack > 0 else 0.0,
        "tpr": float(tp / actual_attack) if actual_attack > 0 else 0.0,
        "tnr": float(tn / actual_normal) if actual_normal > 0 else 0.0,
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0,
            output_dict=True,
        ),
    }

    return metrics


def compare_detectors(
    y_test,
    signature_prediction,
    anomaly_prediction,
) -> dict[str, Any]:
    """
    Evaluate and compare Signature-based and Anomaly-based detectors.
    Both detectors use the same ground-truth labels.
    """

    signature_results = evaluate_detector(
        y_test,
        signature_prediction,
        detector_name="Signature-based",
    )

    anomaly_results = evaluate_detector(
        y_test,
        anomaly_prediction,
        detector_name="Anomaly-based",
    )

    comparison = pd.DataFrame(
        [
            {
                "Detector": result["detector"],
                "Accuracy": result["accuracy"],
                "Precision": result["precision"],
                "Recall": result["recall"],
                "F1-score": result["f1_score"],
                "FPR": result["fpr"],
            }
            for result in [signature_results, anomaly_results]
        ]
    )

    return {
        "signature": signature_results,
        "anomaly": anomaly_results,
        "comparison": comparison,
    }


def print_evaluation(results: dict[str, Any]) -> None:
    """Print evaluation metrics and confusion matrix."""

    print(f"\n===== {results['detector']} Evaluation =====")
    print(f"Accuracy : {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall   : {results['recall']:.4f}")
    print(f"F1-score : {results['f1_score']:.4f}")

    print("\nConfusion Matrix:")
    print(
        pd.DataFrame(
            results["confusion_matrix"],
            index=["Actual Normal", "Actual Attack"],
            columns=["Predicted Normal", "Predicted Attack"],
        )
    )

    print("\nClassification Report:")
    print(
        pd.DataFrame(results["classification_report"]).round(4)
    )


if __name__ == "__main__":
    print("EVALUATION MODULE")
    print("Status: READY")
    print("Available functions:")
    print("- evaluate_detector()")
    print("- compare_detectors()")
    print("- print_evaluation()")
