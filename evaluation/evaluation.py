
"""
Evaluation Module
Project: Intrusion Detection Analysis
Metrics: Accuracy, Precision, Recall, F1-score, Confusion Matrix
"""

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_detector(y_true, y_pred, detector_name="Anomaly Detector"):
    """
    Evaluate intrusion detection predictions.

    Label convention:
        0 = Normal
        1 = Attack
    """

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    valid_labels = {0, 1}

    if not set(y_true).issubset(valid_labels):
        raise ValueError("y_true contains invalid labels.")

    if not set(y_pred).issubset(valid_labels):
        raise ValueError("y_pred contains invalid labels.")

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    matrix = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    return {
        "detector": detector_name,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": matrix.tolist(),
    }
