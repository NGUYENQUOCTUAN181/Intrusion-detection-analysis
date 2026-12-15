"""
Tầng mô hình dữ liệu, kiểm tra hợp lệ và điều phối tích hợp hai thuật toán cho Dashboard.
Dự án: Intrusion Detection Analysis (Nhóm 07) — Đề tài 7
Phạm vi: Khánh Nguyên (`feature/dashboard`) — tích hợp Data Processor, Signature Detector,
Anomaly Detector (Isolation Forest) và Evaluation Module theo docs/API_CONTRACT.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANOMALY_DETECTOR_PATH = PROJECT_ROOT / "modules" / "anomaly_detector.py"
EVALUATION_MODULE_PATH = PROJECT_ROOT / "evaluation" / "evaluation.py"

STATUS_READY = "READY"
STATUS_PENDING = "PENDING"
STATUS_FAILED = "FAILED"

# 4 đặc trưng đầu vào duy nhất theo hợp đồng API (tuyệt đối tách khỏi nhãn ground truth)
FEATURE_COLUMNS = (
    "total_attempts",
    "failed_attempts",
    "successful_attempts",
    "unique_accounts",
)
METADATA_COLUMNS = ("timestamp", "source_ip", "attack_type")
LABEL_NAMES = {0: "Normal (Bình thường)", 1: "Attack (Tấn công)"}

_FORBIDDEN_FEATURE_COLUMNS = ("label", "attack_type")
_VALID_LABELS = {0, 1}

# Bộ lọc hỗ trợ đầy đủ cả chế độ xem đơn mô hình lẫn đối chiếu hai thuật toán
_VIEW_MODE_ALIASES = {
    "Flagged Attacks": ("flagged", None),
    "Sự kiện bị gắn cờ (Attack)": ("flagged", None),
    "Sự kiện bị gắn cờ Attack (Signature)": ("flagged_sig", None),
    "Sự kiện bị gắn cờ Attack (Anomaly)": ("flagged_anom", None),
    "Sự kiện bị gắn cờ Attack (Cả hai hoặc một trong hai)": ("flagged", None),
    "Sự kiện bị gắn cờ Attack (Các detector sẵn sàng)": ("flagged", None),
    "All Test Events": ("all", None),
    "Tất cả sự kiện Test": ("all", None),
    "True Positives (TP)": ("sig_outcome", "TP"),
    "Phát hiện đúng (TP)": ("sig_outcome", "TP"),
    "Signature: Phát hiện đúng (TP)": ("sig_outcome", "TP"),
    "False Positives (FP)": ("sig_outcome", "FP"),
    "Cảnh báo giả (FP)": ("sig_outcome", "FP"),
    "Signature: Cảnh báo giả (FP)": ("sig_outcome", "FP"),
    "False Negatives (FN)": ("sig_outcome", "FN"),
    "Bỏ sót tấn công (FN)": ("sig_outcome", "FN"),
    "Signature: Bỏ sót tấn công (FN)": ("sig_outcome", "FN"),
    "True Negatives (TN)": ("sig_outcome", "TN"),
    "Bình thường đúng (TN)": ("sig_outcome", "TN"),
    "Signature: Bình thường đúng (TN)": ("sig_outcome", "TN"),
    "Anomaly: Phát hiện đúng (TP)": ("anom_outcome", "TP"),
    "Anomaly: Cảnh báo giả (FP)": ("anom_outcome", "FP"),
    "Anomaly: Bỏ sót tấn công (FN)": ("anom_outcome", "FN"),
    "Anomaly: Bình thường đúng (TN)": ("anom_outcome", "TN"),
    "Tất cả ca bất đồng (Signature != Anomaly)": ("disagree_all", None),
    "Bất đồng 1: Chỉ Anomaly bắt được (Sig FN, Anom TP)": ("case_anom_only_tp", None),
    "Bất đồng 2: Chỉ Signature bắt được (Sig TP, Anom FN)": ("case_sig_only_tp", None),
    "Bất đồng 3: Anomaly báo nhầm trên Normal (Sig TN, Anom FP)": ("case_anom_fp", None),
    "Bỏ sót kép: Cả hai không bắt được (Sig FN, Anom FN)": ("case_both_fn", None),
}


@dataclass
class ModuleStatus:
    """Trạng thái thực thi/tích hợp của từng module trong pipeline."""

    name: str
    status: str
    message: str
    detail: str | None = None


@dataclass
class DetectionMetrics:
    """Chỉ số đánh giá phân loại và ma trận nhầm lẫn cho một bộ phát hiện."""

    detector_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]
    tn: int
    fp: int
    fn: int
    tp: int
    total_samples: int
    predicted_attack_count: int
    predicted_attack_rate: float
    actual_attack_count: int
    actual_attack_rate: float
    source: str
    tpr: float = 0.0
    fpr: float = 0.0
    fnr: float = 0.0
    tnr: float = 0.0


@dataclass
class DatasetSummary:
    """Thống kê tổng hợp quy mô và phân bố nhãn cho tập Train và tập Test."""

    train_rows: int
    train_normal_rows: int
    train_attack_rows: int
    test_rows: int
    test_normal_rows: int
    test_attack_rows: int
    test_attack_rate: float
    test_attack_type_counts: dict[str, int]
    feature_columns: list[str]


@dataclass
class DashboardState:
    """Trạng thái tổng hợp trả về cho giao diện Streamlit sau khi chạy pipeline."""

    data_status: ModuleStatus
    signature_status: ModuleStatus
    anomaly_status: ModuleStatus
    evaluation_status: ModuleStatus
    dataset_summary: DatasetSummary | None
    X_train: pd.DataFrame | None
    X_train_normal: pd.DataFrame | None
    X_test: pd.DataFrame | None
    y_train: pd.Series | None
    y_test: pd.Series | None
    test_metadata: pd.DataFrame | None
    signature_metrics: DetectionMetrics | None
    anomaly_metrics: DetectionMetrics | None
    results_df: pd.DataFrame | None


def _validate_binary_series(series: pd.Series, name: str) -> None:
    """Kiểm tra Series chỉ chứa nhãn nhị phân hợp lệ thuộc {0, 1}, không thiếu và không phải bool."""
    if not isinstance(series, pd.Series):
        raise ValueError(f"{name} phải là một pandas Series.")
    if series.isnull().any():
        raise ValueError(f"{name} chứa giá trị bị thiếu (NaN/null).")
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"{name} phải chứa nhãn số nguyên {{0, 1}}, không được dùng kiểu bool.")
    if not pd.api.types.is_numeric_dtype(series):
        raise ValueError(f"{name} phải chứa nhãn dạng số thuộc {{0, 1}}.")
    unique_values = set(series.unique().tolist())
    if not unique_values.issubset(_VALID_LABELS):
        raise ValueError(
            f"{name} chứa giá trị nhãn không hợp lệ: {sorted(unique_values)}. Chỉ chấp nhận {{0, 1}}."
        )
    if any(float(val) not in (0.0, 1.0) for val in unique_values):
        raise ValueError(f"{name} chứa giá trị không phải nhị phân: {sorted(unique_values)}.")


def _validate_feature_frame(df: pd.DataFrame, name: str) -> None:
    """Kiểm tra cấu trúc DataFrame đặc trưng, chống rò rỉ nhãn, kiểm tra thiếu và âm."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{name} phải là một pandas DataFrame.")

    for forbidden in _FORBIDDEN_FEATURE_COLUMNS:
        if forbidden in df.columns:
            raise ValueError(
                f"{name} không được chứa cột ground-truth '{forbidden}' (nguy cơ rò rỉ dữ liệu)."
            )

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{name} bị thiếu các cột đặc trưng bắt buộc: {missing_cols}.")

    if df.isnull().any().any():
        raise ValueError(f"{name} chứa giá trị bị thiếu (NaN/null).")

    feature_subset = df[list(FEATURE_COLUMNS)]
    for col in FEATURE_COLUMNS:
        if pd.api.types.is_bool_dtype(feature_subset[col]) or not pd.api.types.is_numeric_dtype(
            feature_subset[col]
        ):
            raise ValueError(f"Cột đặc trưng '{col}' trong {name} phải là kiểu số.")
        if not np.isfinite(feature_subset[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Cột đặc trưng '{col}' trong {name} chứa giá trị vô hạn (inf/-inf).")

    if (feature_subset < 0).any().any():
        raise ValueError(f"{name} chứa giá trị âm trong các cột đặc trưng.")


def _discover_module_callables(module_name: str) -> list[str]:
    """Import và reload module để liệt kê các hàm/lớp public định nghĩa trực tiếp trong module đó."""
    module = importlib.import_module(module_name)
    module = importlib.reload(module)
    callables: list[str] = []
    for attr_name, obj in inspect.getmembers(module):
        if attr_name.startswith("_"):
            continue
        if callable(obj) and getattr(obj, "__module__", None) == module.__name__:
            callables.append(attr_name)
    return sorted(callables)


def validate_prepared_data(
    prepared: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Kiểm tra chặt chẽ bộ 6 đầu ra trả về từ modules.data_processor.prepare_data()."""
    if not isinstance(prepared, tuple) or len(prepared) != 6:
        raise ValueError(
            "prepare_data() phải trả về đúng tuple 6 phần tử: "
            "(X_train, X_train_normal, X_test, y_train, y_test, test_metadata)."
        )

    X_train, X_train_normal, X_test, y_train, y_test, test_metadata = prepared

    _validate_feature_frame(X_train, "X_train")
    _validate_feature_frame(X_train_normal, "X_train_normal")
    _validate_feature_frame(X_test, "X_test")

    _validate_binary_series(y_train, "y_train")
    _validate_binary_series(y_test, "y_test")

    if not isinstance(test_metadata, pd.DataFrame):
        raise ValueError("test_metadata phải là một pandas DataFrame.")

    missing_meta = [col for col in METADATA_COLUMNS if col not in test_metadata.columns]
    if missing_meta:
        raise ValueError(
            f"test_metadata bị thiếu các cột metadata bắt buộc: {missing_meta}."
        )
    if test_metadata.isnull().any().any():
        raise ValueError("test_metadata chứa giá trị bị thiếu (NaN/null).")

    if len(X_train) != len(y_train) or not X_train.index.equals(y_train.index):
        raise ValueError("X_train và y_train phải có cùng số dòng và index khớp nhau.")

    if (
        len(X_test) != len(y_test)
        or len(X_test) != len(test_metadata)
        or not X_test.index.equals(y_test.index)
        or not X_test.index.equals(test_metadata.index)
    ):
        raise ValueError(
            "X_test, y_test và test_metadata phải có cùng số dòng và index khớp nhau."
        )

    return X_train, X_train_normal, X_test, y_train, y_test, test_metadata


def compute_dataset_summary(
    X_train: pd.DataFrame,
    X_train_normal: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    test_metadata: pd.DataFrame,
) -> DatasetSummary:
    """Tính các số liệu tổng quan cho tập Train, tập con Normal và tập Test."""
    train_rows = int(len(X_train))
    train_normal_rows = int(len(X_train_normal))
    train_attack_rows = int((y_train == 1).sum())

    test_rows = int(len(X_test))
    test_normal_rows = int((y_test == 0).sum())
    test_attack_rows = int((y_test == 1).sum())
    test_attack_rate = float(test_attack_rows / test_rows) if test_rows > 0 else 0.0

    attack_type_counts = {
        str(attack_type): int(count)
        for attack_type, count in test_metadata["attack_type"].value_counts().items()
    }

    return DatasetSummary(
        train_rows=train_rows,
        train_normal_rows=train_normal_rows,
        train_attack_rows=train_attack_rows,
        test_rows=test_rows,
        test_normal_rows=test_normal_rows,
        test_attack_rows=test_attack_rows,
        test_attack_rate=test_attack_rate,
        test_attack_type_counts=attack_type_counts,
        feature_columns=list(FEATURE_COLUMNS),
    )


def run_signature_integration(
    X_test: pd.DataFrame,
) -> tuple[ModuleStatus, pd.DataFrame | None]:
    """Gọi modules.signature_detector.detect_intrusions() trên X_test chỉ gồm 4 đặc trưng."""
    try:
        from modules.signature_detector import detect_intrusions

        _validate_feature_frame(X_test, "X_test")
        model_input = X_test[list(FEATURE_COLUMNS)].copy()
        res = detect_intrusions(model_input)

        if not isinstance(res, pd.DataFrame):
            raise ValueError("Signature Detector phải trả về một pandas DataFrame.")

        required_cols = ["signature_prediction", "signature_reason"]
        missing_cols = [col for col in required_cols if col not in res.columns]
        if missing_cols:
            raise ValueError(
                f"Đầu ra Signature Detector bị thiếu cột bắt buộc: {missing_cols}."
            )

        if len(res) != len(X_test) or not res.index.equals(X_test.index):
            raise ValueError(
                "Số dòng hoặc index đầu ra của Signature Detector không khớp với X_test."
            )

        if res[required_cols].isnull().any().any():
            raise ValueError("Đầu ra Signature Detector chứa giá trị bị thiếu.")

        _validate_binary_series(res["signature_prediction"], "signature_prediction")

        flagged_count = int((res["signature_prediction"] == 1).sum())
        status = ModuleStatus(
            name="Signature Detector",
            status=STATUS_READY,
            message="Phát hiện theo dấu hiệu (Rule-based) chạy thành công.",
            detail=f"Đã kiểm tra {len(res):,} mẫu Test và gắn cờ {flagged_count:,} sự kiện.",
        )
        return status, res
    except Exception as exc:
        return (
            ModuleStatus(
                name="Signature Detector",
                status=STATUS_FAILED,
                message="Lỗi khi thực thi Signature Detector.",
                detail=str(exc),
            ),
            None,
        )


def run_anomaly_integration(
    X_train_normal: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[ModuleStatus, pd.DataFrame | None]:
    """
    Kiểm tra tương thích và thực thi modules.anomaly_detector.run_anomaly_detection()
    trên X_train_normal (chỉ mẫu Normal) và X_test (4 đặc trưng).
    """
    if not ANOMALY_DETECTOR_PATH.exists():
        return (
            ModuleStatus(
                name="Anomaly Detector",
                status=STATUS_PENDING,
                message="Chờ tích hợp / Module chưa tồn tại",
                detail="Chưa tìm thấy tệp modules/anomaly_detector.py.",
            ),
            None,
        )

    try:
        source_text = ANOMALY_DETECTOR_PATH.read_text(encoding="utf-8")
        if not source_text.strip():
            return (
                ModuleStatus(
                    name="Anomaly Detector",
                    status=STATUS_PENDING,
                    message="Chờ tích hợp / Tệp module đang rỗng",
                    detail="modules/anomaly_detector.py hiện có 0 byte.",
                ),
                None,
            )

        module = importlib.reload(importlib.import_module("modules.anomaly_detector"))
        callables = _discover_module_callables("modules.anomaly_detector")
        if not callables:
            return (
                ModuleStatus(
                    name="Anomaly Detector",
                    status=STATUS_PENDING,
                    message="Chờ tích hợp / Chưa có hàm public",
                    detail="modules/anomaly_detector.py chưa công bố hàm public.",
                ),
                None,
            )

        mod_features = getattr(module, "FEATURE_COLUMNS", None)
        if isinstance(mod_features, (list, tuple)):
            missing_in_dataset = [col for col in mod_features if col not in X_test.columns]
            if missing_in_dataset:
                return (
                    ModuleStatus(
                        name="Anomaly Detector",
                        status=STATUS_PENDING,
                        message="Chờ tích hợp / API & schema chưa tương thích hợp đồng",
                        detail=(
                            f"Module yêu cầu các cột {list(mod_features)} không khớp X_test ({list(X_test.columns)})."
                        ),
                    ),
                    None,
                )

        run_fn = getattr(module, "run_anomaly_detection", None)
        if not callable(run_fn):
            return (
                ModuleStatus(
                    name="Anomaly Detector",
                    status=STATUS_PENDING,
                    message="Chờ tích hợp / Thiếu hàm run_anomaly_detection()",
                    detail=f"Hiện chỉ tìm thấy {callables}; cần hàm run_anomaly_detection(X_train_normal, X_test).",
                ),
                None,
            )

        _validate_feature_frame(X_train_normal, "X_train_normal")
        _validate_feature_frame(X_test, "X_test")

        train_input = X_train_normal[list(FEATURE_COLUMNS)].copy()
        test_input = X_test[list(FEATURE_COLUMNS)].copy()

        output = run_fn(train_input, test_input)
        res = output[1] if isinstance(output, tuple) and len(output) == 2 else output

        if not isinstance(res, pd.DataFrame):
            raise ValueError("Anomaly Detector phải trả về pandas DataFrame hoặc tuple (model, DataFrame).")

        required_cols = ["anomaly_prediction", "anomaly_score"]
        missing_cols = [col for col in required_cols if col not in res.columns]
        if missing_cols:
            raise ValueError(f"Đầu ra Anomaly Detector bị thiếu cột bắt buộc: {missing_cols}.")

        if len(res) != len(X_test) or not res.index.equals(X_test.index):
            raise ValueError("Số dòng hoặc index đầu ra Anomaly Detector không khớp với X_test.")

        if res[required_cols].isnull().any().any():
            raise ValueError("Đầu ra Anomaly Detector chứa giá trị bị thiếu.")

        _validate_binary_series(res["anomaly_prediction"], "anomaly_prediction")
        if not pd.api.types.is_numeric_dtype(res["anomaly_score"]) or not np.isfinite(
            res["anomaly_score"].to_numpy(dtype=float)
        ).all():
            raise ValueError("Cột anomaly_score phải chứa giá trị số hữu hạn.")

        flagged_count = int((res["anomaly_prediction"] == 1).sum())
        score_min = float(res["anomaly_score"].min())
        score_max = float(res["anomaly_score"].max())
        status = ModuleStatus(
            name="Anomaly Detector",
            status=STATUS_READY,
            message="Phát hiện bất thường (Isolation Forest) chạy thành công.",
            detail=(
                f"Huấn luyện trên {len(train_input):,} mẫu Normal; gắn cờ {flagged_count:,}/{len(res):,} mẫu Test "
                f"(anomaly_score từ {score_min:.4f} đến {score_max:.4f}, điểm càng cao càng bất thường)."
            ),
        )
        return status, res
    except Exception as exc:
        return (
            ModuleStatus(
                name="Anomaly Detector",
                status=STATUS_FAILED,
                message="Lỗi khi thực thi Anomaly Detector.",
                detail=str(exc),
            ),
            None,
        )


def check_anomaly_integration(
    X_train_normal: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[ModuleStatus, pd.DataFrame | None]:
    """Alias giữ tương thích ngược gọi run_anomaly_integration()."""
    return run_anomaly_integration(X_train_normal, X_test)


def check_evaluation_module() -> ModuleStatus:
    """Kiểm tra evaluation/evaluation.py và xác nhận API đánh giá chính thức."""
    pending_msg = "Đang dùng bộ chuyển đổi metric của Dashboard (evaluation.py đang chờ)"
    pending_detail = (
        "Tạm sử dụng sklearn.metrics trong dashboard/pipeline.py cho đến khi "
        "evaluation/evaluation.py có API công khai."
    )

    if not EVALUATION_MODULE_PATH.exists():
        return ModuleStatus(
            name="Evaluation",
            status=STATUS_PENDING,
            message=pending_msg,
            detail=pending_detail,
        )

    try:
        source_text = EVALUATION_MODULE_PATH.read_text(encoding="utf-8")
        if not source_text.strip():
            return ModuleStatus(
                name="Evaluation",
                status=STATUS_PENDING,
                message=pending_msg,
                detail=pending_detail,
            )

        module = importlib.reload(importlib.import_module("evaluation.evaluation"))
        callables = _discover_module_callables("evaluation.evaluation")
        if callable(getattr(module, "evaluate_detector", None)) and callable(
            getattr(module, "compare_detectors", None)
        ):
            return ModuleStatus(
                name="Evaluation",
                status=STATUS_READY,
                message="Đã tích hợp evaluation/evaluation.py chính thức.",
                detail="Đang sử dụng evaluate_detector() và compare_detectors() trên cùng y_test (Positive = Attack 1).",
            )

        return ModuleStatus(
            name="Evaluation",
            status=STATUS_PENDING,
            message=pending_msg,
            detail=(
                f"Tìm thấy {callables} trong evaluation/evaluation.py nhưng thiếu evaluate_detector()/compare_detectors()."
            ),
        )
    except Exception as exc:
        return ModuleStatus(
            name="Evaluation",
            status=STATUS_FAILED,
            message="Lỗi import module Evaluation.",
            detail=str(exc),
        )


def compute_detection_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    detector_name: str,
    source: str | None = None,
) -> DetectionMetrics:
    """
    Tính đầy đủ các chỉ số Accuracy, Precision, Recall (TPR), F1-score, FPR, FNR, TNR
    và Confusion Matrix (lớp dương = 1 Attack) ưu tiên qua evaluation/evaluation.py.
    """
    _validate_binary_series(y_true, "y_true")
    _validate_binary_series(y_pred, "y_pred")

    if len(y_true) == 0:
        raise ValueError("y_true và y_pred không được rỗng.")
    if len(y_true) != len(y_pred) or not y_true.index.equals(y_pred.index):
        raise ValueError("y_true và y_pred phải có cùng số dòng và index khớp nhau.")

    y_true_int = y_true.astype(int)
    y_pred_int = y_pred.astype(int)

    resolved_source = source
    eval_used = False
    if EVALUATION_MODULE_PATH.exists() and EVALUATION_MODULE_PATH.read_text(encoding="utf-8").strip():
        try:
            eval_mod = importlib.import_module("evaluation.evaluation")
            evaluate_fn = getattr(eval_mod, "evaluate_detector", None)
            if callable(evaluate_fn):
                eval_res = evaluate_fn(y_true_int, y_pred_int, detector_name=detector_name)
                acc = float(eval_res["accuracy"])
                prec = float(eval_res["precision"])
                rec = float(eval_res["recall"])
                f1 = float(eval_res["f1_score"])
                cm = np.asarray(eval_res["confusion_matrix"], dtype=int)
                eval_used = True
                if resolved_source is None:
                    resolved_source = "evaluation/evaluation.py :: evaluate_detector()"
        except Exception:
            eval_used = False

    if not eval_used:
        acc = float(accuracy_score(y_true_int, y_pred_int))
        prec = float(precision_score(y_true_int, y_pred_int, pos_label=1, zero_division=0))
        rec = float(recall_score(y_true_int, y_pred_int, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_true_int, y_pred_int, pos_label=1, zero_division=0))
        cm = confusion_matrix(y_true_int, y_pred_int, labels=[0, 1])
        if resolved_source is None:
            resolved_source = "Bộ chuyển đổi metric phía Dashboard (sklearn.metrics)"

    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    actual_normal = tn + fp
    actual_attack = tp + fn

    tpr = float(tp / actual_attack) if actual_attack > 0 else 0.0
    fpr = float(fp / actual_normal) if actual_normal > 0 else 0.0
    fnr = float(fn / actual_attack) if actual_attack > 0 else 0.0
    tnr = float(tn / actual_normal) if actual_normal > 0 else 0.0

    total_samples = int(len(y_true_int))
    predicted_attack_count = int((y_pred_int == 1).sum())
    predicted_attack_rate = float(predicted_attack_count / total_samples)
    actual_attack_count = int((y_true_int == 1).sum())
    actual_attack_rate = float(actual_attack_count / total_samples)

    return DetectionMetrics(
        detector_name=detector_name,
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        confusion_matrix=[[tn, fp], [fn, tp]],
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        total_samples=total_samples,
        predicted_attack_count=predicted_attack_count,
        predicted_attack_rate=predicted_attack_rate,
        actual_attack_count=actual_attack_count,
        actual_attack_rate=actual_attack_rate,
        source=resolved_source,
        tpr=tpr,
        fpr=fpr,
        fnr=fnr,
        tnr=tnr,
    )


def classify_outcome(actual: int, predicted: int) -> str:
    """Phân loại một cặp (nhãn thực tế, nhãn dự đoán) thành TP, FP, FN hoặc TN."""
    if isinstance(actual, bool) or isinstance(predicted, bool):
        raise ValueError("actual và predicted phải là số nguyên thuộc {0, 1}.")
    if actual not in _VALID_LABELS or predicted not in _VALID_LABELS:
        raise ValueError(
            f"Giá trị đầu vào không hợp lệ actual={actual!r}, predicted={predicted!r}. Chỉ nhận 0 hoặc 1."
        )

    if actual == 1 and predicted == 1:
        return "TP"
    if actual == 0 and predicted == 1:
        return "FP"
    if actual == 1 and predicted == 0:
        return "FN"
    return "TN"


def _compute_outcomes_vectorized(actual: pd.Series, predicted: pd.Series) -> pd.Series:
    """Tính nhanh nhãn đối chiếu TP/FP/FN/TN cho toàn bộ cột sau khi đã kiểm tra hợp lệ."""
    act_arr = actual.to_numpy(dtype=int)
    pred_arr = predicted.to_numpy(dtype=int)
    outcomes = np.select(
        [
            (act_arr == 1) & (pred_arr == 1),
            (act_arr == 0) & (pred_arr == 1),
            (act_arr == 1) & (pred_arr == 0),
        ],
        ["TP", "FP", "FN"],
        default="TN",
    )
    return pd.Series(outcomes, index=actual.index, dtype="object")


def _compute_agreement_status_vectorized(
    actual: pd.Series,
    sig_pred: pd.Series,
    anom_pred: pd.Series,
) -> pd.Series:
    """Phân loại trạng thái đồng thuận/bất đồng giữa Signature và Anomaly theo từng dòng Test."""
    act = actual.to_numpy(dtype=int)
    sig = sig_pred.to_numpy(dtype=int)
    anom = anom_pred.to_numpy(dtype=int)
    labels = np.select(
        [
            (sig == 1) & (anom == 1) & (act == 1),
            (sig == 0) & (anom == 0) & (act == 0),
            (sig == 0) & (anom == 1) & (act == 1),
            (sig == 1) & (anom == 0) & (act == 1),
            (sig == 0) & (anom == 1) & (act == 0),
            (sig == 1) & (anom == 0) & (act == 0),
            (sig == 1) & (anom == 1) & (act == 0),
            (sig == 0) & (anom == 0) & (act == 1),
        ],
        [
            "Đồng thuận Attack (Sig TP & Anom TP)",
            "Đồng thuận Normal (Sig TN & Anom TN)",
            "Bất đồng 1: Chỉ Anomaly bắt được (Sig FN, Anom TP)",
            "Bất đồng 2: Chỉ Signature bắt được (Sig TP, Anom FN)",
            "Bất đồng 3: Anomaly báo nhầm trên Normal (Sig TN, Anom FP)",
            "Bất đồng: Signature báo nhầm trên Normal (Sig FP, Anom TN)",
            "Đồng thuận sai trên Normal (Sig FP & Anom FP)",
            "Bỏ sót kép trên Attack (Sig FN & Anom FN)",
        ],
        default="Khác",
    )
    return pd.Series(labels, index=actual.index, dtype="object")


def build_test_results_table(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_metadata: pd.DataFrame,
    signature_result: pd.DataFrame | None = None,
    anomaly_result: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Ghép bảng kết quả Test duy nhất sau khi xác nhận khớp index giữa đặc trưng, nhãn, metadata và dự đoán."""
    _validate_feature_frame(X_test, "X_test")
    _validate_binary_series(y_test, "y_test")

    if not isinstance(test_metadata, pd.DataFrame):
        raise ValueError("test_metadata phải là một pandas DataFrame.")
    missing_meta = [col for col in METADATA_COLUMNS if col not in test_metadata.columns]
    if missing_meta:
        raise ValueError(f"test_metadata bị thiếu các cột bắt buộc: {missing_meta}.")
    if test_metadata.isnull().any().any():
        raise ValueError("test_metadata chứa giá trị bị thiếu.")

    if (
        len(X_test) != len(y_test)
        or len(X_test) != len(test_metadata)
        or not X_test.index.equals(y_test.index)
        or not X_test.index.equals(test_metadata.index)
    ):
        raise ValueError(
            "X_test, y_test và test_metadata phải có cùng độ dài và index khớp nhau."
        )

    if signature_result is not None:
        if not isinstance(signature_result, pd.DataFrame):
            raise ValueError("signature_result phải là một pandas DataFrame.")
        sig_cols = ["signature_prediction", "signature_reason"]
        missing_sig = [col for col in sig_cols if col not in signature_result.columns]
        if missing_sig:
            raise ValueError(f"signature_result bị thiếu cột: {missing_sig}.")
        if (
            len(signature_result) != len(X_test)
            or not signature_result.index.equals(X_test.index)
        ):
            raise ValueError(
                "signature_result phải có cùng số dòng và index với X_test."
            )
        if signature_result[sig_cols].isnull().any().any():
            raise ValueError("signature_result chứa giá trị bị thiếu.")
        _validate_binary_series(
            signature_result["signature_prediction"], "signature_prediction"
        )

    if anomaly_result is not None:
        if not isinstance(anomaly_result, pd.DataFrame):
            raise ValueError("anomaly_result phải là một pandas DataFrame.")
        if "anomaly_prediction" not in anomaly_result.columns:
            raise ValueError("anomaly_result bị thiếu cột 'anomaly_prediction'.")
        if (
            len(anomaly_result) != len(X_test)
            or not anomaly_result.index.equals(X_test.index)
        ):
            raise ValueError(
                "anomaly_result phải có cùng số dòng và index với X_test."
            )
        if anomaly_result["anomaly_prediction"].isnull().any():
            raise ValueError("anomaly_result['anomaly_prediction'] chứa giá trị bị thiếu.")
        _validate_binary_series(
            anomaly_result["anomaly_prediction"], "anomaly_prediction"
        )

    data: dict[str, Any] = {
        "row_id": list(range(len(X_test))),
        "timestamp": test_metadata["timestamp"].astype(str),
        "source_ip": test_metadata["source_ip"].astype(str),
        "total_attempts": X_test["total_attempts"],
        "failed_attempts": X_test["failed_attempts"],
        "successful_attempts": X_test["successful_attempts"],
        "unique_accounts": X_test["unique_accounts"],
    }

    if signature_result is not None:
        data["signature_prediction"] = signature_result["signature_prediction"].astype(int)
        data["signature_reason"] = signature_result["signature_reason"].astype(str)

    if anomaly_result is not None:
        data["anomaly_prediction"] = anomaly_result["anomaly_prediction"].astype(int)
        if "anomaly_score" in anomaly_result.columns:
            data["anomaly_score"] = anomaly_result["anomaly_score"].astype(float)

    actual_label = y_test.astype(int)
    data["actual_label"] = actual_label
    data["actual_attack_type"] = test_metadata["attack_type"].astype(str)

    if signature_result is not None:
        data["signature_outcome"] = _compute_outcomes_vectorized(
            actual_label, data["signature_prediction"]
        )

    if anomaly_result is not None:
        data["anomaly_outcome"] = _compute_outcomes_vectorized(
            actual_label, data["anomaly_prediction"]
        )

    if signature_result is not None and anomaly_result is not None:
        data["agreement_status"] = _compute_agreement_status_vectorized(
            actual_label,
            data["signature_prediction"],
            data["anomaly_prediction"],
        )

    return pd.DataFrame(data, index=X_test.index)


def filter_events(
    results_df: pd.DataFrame,
    view_mode: str = "Flagged Attacks",
    signature_reasons: list[str] | None = None,
    actual_labels: list[int] | None = None,
    actual_attack_types: list[str] | None = None,
    anomaly_score_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Lọc bảng sự kiện Test theo chế độ xem và bộ lọc mà không làm biến đổi DataFrame gốc."""
    if view_mode not in _VIEW_MODE_ALIASES:
        raise ValueError(
            f"Chế độ xem view_mode không hợp lệ: {view_mode!r}. "
            f"Các giá trị hợp lệ: {sorted(_VIEW_MODE_ALIASES)}."
        )

    mode_kind, target_outcome = _VIEW_MODE_ALIASES[view_mode]
    filtered = results_df.copy()

    if mode_kind == "flagged":
        flag_mask = pd.Series(False, index=filtered.index)
        has_flag_col = False
        if "signature_prediction" in filtered.columns:
            flag_mask = flag_mask | (filtered["signature_prediction"] == 1)
            has_flag_col = True
        if "anomaly_prediction" in filtered.columns:
            flag_mask = flag_mask | (filtered["anomaly_prediction"] == 1)
            has_flag_col = True
        filtered = filtered.loc[flag_mask] if has_flag_col else filtered.iloc[0:0]
    elif mode_kind == "flagged_sig":
        filtered = (
            filtered.loc[filtered["signature_prediction"] == 1]
            if "signature_prediction" in filtered.columns
            else filtered.iloc[0:0]
        )
    elif mode_kind == "flagged_anom":
        filtered = (
            filtered.loc[filtered["anomaly_prediction"] == 1]
            if "anomaly_prediction" in filtered.columns
            else filtered.iloc[0:0]
        )
    elif mode_kind == "sig_outcome":
        filtered = (
            filtered.loc[filtered["signature_outcome"] == target_outcome]
            if "signature_outcome" in filtered.columns
            else filtered.iloc[0:0]
        )
    elif mode_kind == "anom_outcome":
        filtered = (
            filtered.loc[filtered["anomaly_outcome"] == target_outcome]
            if "anomaly_outcome" in filtered.columns
            else filtered.iloc[0:0]
        )
    elif mode_kind == "disagree_all":
        if {"signature_prediction", "anomaly_prediction"}.issubset(filtered.columns):
            filtered = filtered.loc[
                filtered["signature_prediction"] != filtered["anomaly_prediction"]
            ]
        else:
            filtered = filtered.iloc[0:0]
    elif mode_kind == "case_anom_only_tp":
        if {"signature_prediction", "anomaly_prediction", "actual_label"}.issubset(filtered.columns):
            filtered = filtered.loc[
                (filtered["signature_prediction"] == 0)
                & (filtered["anomaly_prediction"] == 1)
                & (filtered["actual_label"] == 1)
            ]
        else:
            filtered = filtered.iloc[0:0]
    elif mode_kind == "case_sig_only_tp":
        if {"signature_prediction", "anomaly_prediction", "actual_label"}.issubset(filtered.columns):
            filtered = filtered.loc[
                (filtered["signature_prediction"] == 1)
                & (filtered["anomaly_prediction"] == 0)
                & (filtered["actual_label"] == 1)
            ]
        else:
            filtered = filtered.iloc[0:0]
    elif mode_kind == "case_anom_fp":
        if {"signature_prediction", "anomaly_prediction", "actual_label"}.issubset(filtered.columns):
            filtered = filtered.loc[
                (filtered["signature_prediction"] == 0)
                & (filtered["anomaly_prediction"] == 1)
                & (filtered["actual_label"] == 0)
            ]
        else:
            filtered = filtered.iloc[0:0]
    elif mode_kind == "case_both_fn":
        if {"signature_prediction", "anomaly_prediction", "actual_label"}.issubset(filtered.columns):
            filtered = filtered.loc[
                (filtered["signature_prediction"] == 0)
                & (filtered["anomaly_prediction"] == 0)
                & (filtered["actual_label"] == 1)
            ]
        else:
            filtered = filtered.iloc[0:0]

    if signature_reasons and "signature_reason" in filtered.columns:
        filtered = filtered.loc[filtered["signature_reason"].isin(signature_reasons)]

    if actual_labels is not None and len(actual_labels) > 0 and "actual_label" in filtered.columns:
        filtered = filtered.loc[filtered["actual_label"].isin(actual_labels)]

    if actual_attack_types and "actual_attack_type" in filtered.columns:
        filtered = filtered.loc[filtered["actual_attack_type"].isin(actual_attack_types)]

    if anomaly_score_range is not None and "anomaly_score" in filtered.columns:
        low, high = anomaly_score_range
        filtered = filtered.loc[
            (filtered["anomaly_score"] >= float(low))
            & (filtered["anomaly_score"] <= float(high))
        ]

    return filtered.copy()


def compute_attack_type_breakdown(results_df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp số bản ghi và tỉ lệ gắn cờ của Signature, Anomaly và kết hợp (OR) theo actual_attack_type."""
    if "actual_attack_type" not in results_df.columns:
        raise ValueError("results_df phải chứa cột 'actual_attack_type'.")

    has_sig = "signature_prediction" in results_df.columns
    has_anom = "anomaly_prediction" in results_df.columns

    if results_df.empty:
        cols = ["actual_attack_type", "total_records"]
        if has_sig:
            cols.extend(["signature_flagged_count", "signature_flagged_rate_pct"])
        if has_anom:
            cols.extend(["anomaly_flagged_count", "anomaly_flagged_rate_pct"])
        if has_sig and has_anom:
            cols.extend(["both_flagged_count", "either_flagged_count", "either_flagged_rate_pct"])
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []
    for attack_type, group in results_df.groupby("actual_attack_type", dropna=False):
        total_records = int(len(group))
        row: dict[str, Any] = {
            "actual_attack_type": str(attack_type),
            "total_records": total_records,
        }
        if has_sig:
            sig_flg = int((group["signature_prediction"] == 1).sum())
            row["signature_flagged_count"] = sig_flg
            row["signature_flagged_rate_pct"] = round(sig_flg / total_records * 100.0, 2)
        if has_anom:
            anom_flg = int((group["anomaly_prediction"] == 1).sum())
            row["anomaly_flagged_count"] = anom_flg
            row["anomaly_flagged_rate_pct"] = round(anom_flg / total_records * 100.0, 2)
        if has_sig and has_anom:
            sig_mask = group["signature_prediction"] == 1
            anom_mask = group["anomaly_prediction"] == 1
            both_flg = int((sig_mask & anom_mask).sum())
            either_flg = int((sig_mask | anom_mask).sum())
            row["both_flagged_count"] = both_flg
            row["either_flagged_count"] = either_flg
            row["either_flagged_rate_pct"] = round(either_flg / total_records * 100.0, 2)
        rows.append(row)

    breakdown_df = pd.DataFrame(rows)
    breakdown_df = breakdown_df.sort_values(
        by=["total_records", "actual_attack_type"],
        ascending=[False, True],
    ).reset_index(drop=True)
    return breakdown_df


def compute_agreement_matrix(results_df: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng ma trận đồng thuận 2x2 giữa signature_prediction và anomaly_prediction."""
    if not {"signature_prediction", "anomaly_prediction"}.issubset(results_df.columns):
        return pd.DataFrame()
    return pd.crosstab(
        results_df["signature_prediction"].rename("Signature (0/1)"),
        results_df["anomaly_prediction"].rename("Anomaly (0/1)"),
        margins=True,
        margins_name="Tổng",
    )


def compute_disagreement_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp số lượng từng trường hợp đồng thuận / bất đồng kèm phân loại kịch bản."""
    if "agreement_status" not in results_df.columns:
        return pd.DataFrame(columns=["agreement_status", "count", "share_pct"])

    total = len(results_df)
    counts = results_df["agreement_status"].value_counts()
    rows = []
    for status_label, count in counts.items():
        cnt = int(count)
        rows.append(
            {
                "agreement_status": str(status_label),
                "count": cnt,
                "share_pct": round(cnt / total * 100.0, 2) if total > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_hybrid_or_metrics(
    results_df: pd.DataFrame,
    source: str | None = None,
) -> DetectionMetrics | None:
    """
    Tính chỉ số tham khảo bổ sung cho tổ hợp OR (Signature == 1 hoặc Anomaly == 1)
    trên cùng tập Test và ground truth (không thay thế hai mô hình gốc).
    """
    required = {"actual_label", "signature_prediction", "anomaly_prediction"}
    if not required.issubset(results_df.columns) or results_df.empty:
        return None
    or_pred = (
        (results_df["signature_prediction"].astype(int) == 1)
        | (results_df["anomaly_prediction"].astype(int) == 1)
    ).astype(int)
    return compute_detection_metrics(
        results_df["actual_label"].astype(int),
        or_pred,
        detector_name="Hybrid OR (Phân tích bổ sung)",
        source=source or "Kết hợp (signature_prediction | anomaly_prediction)",
    )


def compute_signature_rule_overlap_count(df: pd.DataFrame) -> int:
    """Đếm số bản ghi thỏa đồng thời cả điều kiện thô của Brute Force và Password Spraying."""
    if df.empty or not {"total_attempts", "failed_attempts", "unique_accounts"}.issubset(df.columns):
        return 0
    total = df["total_attempts"]
    failed = df["failed_attempts"]
    accounts = df["unique_accounts"]
    failure_rate = failed.div(total.where(total > 0, 1))
    bf_raw = (failed >= 10) & (failure_rate >= 0.80)
    ps_raw = (accounts >= 5) & (failure_rate >= 0.60)
    return int((bf_raw & ps_raw).sum())


def compute_data_audit_summary(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """
    Kiểm tra chất lượng dữ liệu (duplicate/overlap từ train.csv & test.csv) và đo ranh giới
    tách lớp theo ngưỡng đơn giản total_attempts >= 8 để giải thích separability by construction.
    """
    from modules.data_processor import load_datasets

    audit: dict[str, Any] = {
        "train_full_duplicates": 0,
        "test_full_duplicates": 0,
        "train_timestamp_ip_duplicates": 0,
        "test_timestamp_ip_duplicates": 0,
        "train_test_exact_overlap": 0,
        "raw_rows": None,
        "raw_exists": False,
        "pcap_or_flow_found": False,
    }
    raw_file = PROJECT_ROOT / "data" / "raw" / "login_intrusion_dataset.csv"
    if raw_file.exists():
        audit["raw_exists"] = True
        audit["raw_rows"] = int(len(pd.read_csv(raw_file)))

    train_df, test_df = load_datasets()
    audit["train_full_duplicates"] = int(train_df.duplicated().sum())
    audit["test_full_duplicates"] = int(test_df.duplicated().sum())

    duplicate_key = ["timestamp", "source_ip"]
    if set(duplicate_key).issubset(train_df.columns):
        audit["train_timestamp_ip_duplicates"] = int(
            train_df.duplicated(subset=duplicate_key).sum()
        )
    if set(duplicate_key).issubset(test_df.columns):
        audit["test_timestamp_ip_duplicates"] = int(
            test_df.duplicated(subset=duplicate_key).sum()
        )

    common_columns = [column for column in train_df.columns if column in test_df.columns]
    if common_columns:
        train_records = train_df[common_columns].drop_duplicates()
        audit["train_test_exact_overlap"] = int(
            test_df[common_columns].merge(train_records, on=common_columns, how="inner").shape[0]
        )

    for split_name, X_split, y_split in (("train", X_train, y_train), ("test", X_test, y_test)):
        if not X_split.empty and "total_attempts" in X_split.columns:
            pred = (X_split["total_attempts"] >= 8).astype(int)
            m = compute_detection_metrics(
                y_split.astype(int),
                pred,
                detector_name=f"Threshold total_attempts>=8 ({split_name})",
                source="Audit ranh giới đặc trưng",
            )
            audit[f"{split_name}_ge8_accuracy"] = m.accuracy
            audit[f"{split_name}_ge8_precision"] = m.precision
            audit[f"{split_name}_ge8_recall"] = m.recall
            audit[f"{split_name}_ge8_fpr"] = m.fpr

    return audit


def compute_test_correlation_matrix(results_df: pd.DataFrame) -> pd.DataFrame:
    """Tính ma trận tương quan Pearson trên tập Test phục vụ trực quan hóa EDA (sau suy luận)."""
    target_cols = list(FEATURE_COLUMNS)
    if "actual_label" in results_df.columns:
        target_cols.append("actual_label")

    missing = [col for col in FEATURE_COLUMNS if col not in results_df.columns]
    if missing:
        raise ValueError(f"results_df bị thiếu các cột đặc trưng: {missing}.")

    if results_df.empty:
        return pd.DataFrame(index=target_cols, columns=target_cols, dtype=float)

    return results_df[target_cols].astype(float).corr(method="pearson")


def run_dashboard_pipeline() -> DashboardState:
    """Điểm chạy duy nhất của pipeline Dashboard: nạp dữ liệu, chạy cả 2 detector và đánh giá."""
    evaluation_status = check_evaluation_module()

    try:
        from modules.data_processor import prepare_data

        prepared = prepare_data()
        (
            X_train,
            X_train_normal,
            X_test,
            y_train,
            y_test,
            test_metadata,
        ) = validate_prepared_data(prepared)
        dataset_summary = compute_dataset_summary(
            X_train, X_train_normal, X_test, y_train, y_test, test_metadata
        )
        data_status = ModuleStatus(
            name="Data Processor",
            status=STATUS_READY,
            message="Đã nạp và kiểm tra hợp lệ dữ liệu Train/Test.",
            detail=(
                f"Train: {len(X_train):,} dòng ({len(X_train_normal):,} Normal), "
                f"Test: {len(X_test):,} dòng."
            ),
        )
    except (FileNotFoundError, ImportError, ValueError, Exception) as exc:
        data_status = ModuleStatus(
            name="Data Processor",
            status=STATUS_FAILED,
            message="Lỗi nạp hoặc kiểm tra dữ liệu đầu vào.",
            detail=str(exc),
        )
        failure_detail = f"Dừng các bước phụ thuộc do lỗi dữ liệu nền tảng: {exc}"
        return DashboardState(
            data_status=data_status,
            signature_status=ModuleStatus(
                name="Signature Detector",
                status=STATUS_FAILED,
                message="Bỏ qua Signature Detector do lỗi dữ liệu.",
                detail=failure_detail,
            ),
            anomaly_status=ModuleStatus(
                name="Anomaly Detector",
                status=STATUS_FAILED,
                message="Bỏ qua Anomaly Detector do lỗi dữ liệu.",
                detail=failure_detail,
            ),
            evaluation_status=evaluation_status,
            dataset_summary=None,
            X_train=None,
            X_train_normal=None,
            X_test=None,
            y_train=None,
            y_test=None,
            test_metadata=None,
            signature_metrics=None,
            anomaly_metrics=None,
            results_df=None,
        )

    signature_status, signature_result = run_signature_integration(X_test)
    anomaly_status, anomaly_result = run_anomaly_integration(X_train_normal, X_test)

    metric_source = (
        "evaluation/evaluation.py :: evaluate_detector()"
        if evaluation_status.status == STATUS_READY
        else "Bộ chuyển đổi metric phía Dashboard (sklearn.metrics)"
    )

    signature_metrics: DetectionMetrics | None = None
    if signature_result is not None:
        try:
            signature_metrics = compute_detection_metrics(
                y_test,
                signature_result["signature_prediction"],
                detector_name="Signature Detector",
                source=metric_source,
            )
        except Exception as exc:
            signature_status = ModuleStatus(
                name="Signature Detector",
                status=STATUS_FAILED,
                message="Lỗi khi tính chỉ số đánh giá Signature Detector.",
                detail=str(exc),
            )
            signature_result = None
            signature_metrics = None

    anomaly_metrics: DetectionMetrics | None = None
    if anomaly_result is not None and "anomaly_prediction" in anomaly_result.columns:
        try:
            anomaly_metrics = compute_detection_metrics(
                y_test,
                anomaly_result["anomaly_prediction"],
                detector_name="Anomaly Detector (Isolation Forest)",
                source=metric_source,
            )
        except Exception as exc:
            anomaly_status = ModuleStatus(
                name="Anomaly Detector",
                status=STATUS_FAILED,
                message="Lỗi khi tính chỉ số đánh giá Anomaly Detector.",
                detail=str(exc),
            )
            anomaly_result = None
            anomaly_metrics = None

    try:
        results_df = build_test_results_table(
            X_test=X_test,
            y_test=y_test,
            test_metadata=test_metadata,
            signature_result=signature_result,
            anomaly_result=anomaly_result,
        )
    except Exception as exc:
        results_df = None
        data_status = ModuleStatus(
            name="Data Processor",
            status=STATUS_FAILED,
            message="Không thể ghép bảng kết quả Test do lỗi căn chỉnh.",
            detail=str(exc),
        )

    return DashboardState(
        data_status=data_status,
        signature_status=signature_status,
        anomaly_status=anomaly_status,
        evaluation_status=evaluation_status,
        dataset_summary=dataset_summary,
        X_train=X_train,
        X_train_normal=X_train_normal,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        test_metadata=test_metadata,
        signature_metrics=signature_metrics,
        anomaly_metrics=anomaly_metrics,
        results_df=results_df,
    )
