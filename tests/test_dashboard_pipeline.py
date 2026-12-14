"""
Bộ kiểm thử tự động cho Dashboard Phân tích Phát hiện Xâm nhập (Khánh Nguyên).

Bao gồm đầy đủ các nhóm kiểm thử theo Phase 9:
A. Unit tests cho các hàm helper (validation, metrics adapter, ghép bảng, bộ lọc, biểu đồ).
B. Data integration test trên CSV thật qua `modules/data_processor.py`.
C. Signature integration test trên `detect_intrusions(X_test.copy())` thật.
D. Anomaly & Evaluation pending gate test (đảm bảo không giả lập số liệu hay chấm pass giả).
E. Streamlit `AppTest` smoke test cho toàn bộ giao diện `app.py` tiếng Việt.
"""

from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

# Tắt thu thập telemetry khi chạy test offline/sandbox để tiến trình Python thoát sạch ngay sau khi xong
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import pandas as pd
from matplotlib.figure import Figure
from streamlit.testing.v1 import AppTest

from dashboard.charts import (
    plot_attack_type_detection_breakdown,
    plot_attack_type_distribution,
    plot_behavior_scatter,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_boxplots_by_attack_type,
    plot_feature_distributions,
    plot_metrics_comparison,
    plot_signature_reason_distribution,
    plot_single_detector_metrics,
    plot_split_overview,
    plot_test_class_distribution,
)
from dashboard.pipeline import (
    FEATURE_COLUMNS,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_READY,
    build_test_results_table,
    check_anomaly_integration,
    check_evaluation_module,
    classify_outcome,
    compute_attack_type_breakdown,
    compute_detection_metrics,
    compute_test_correlation_matrix,
    filter_events,
    run_dashboard_pipeline,
    validate_prepared_data,
)
from modules.data_processor import prepare_data
from modules.signature_detector import detect_intrusions


def _make_sample_prepared_tuple() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame
]:
    """Tạo fixture nhỏ phục vụ unit test độc lập với CSV thật."""
    X_train = pd.DataFrame(
        [
            [4, 0, 4, 1],
            [20, 18, 2, 1],
            [3, 1, 2, 1],
            [15, 12, 3, 8],
        ],
        columns=list(FEATURE_COLUMNS),
        index=[10, 11, 12, 13],
    )
    y_train = pd.Series([0, 1, 0, 1], index=X_train.index, name="label")
    X_train_normal = X_train.loc[y_train == 0].copy()

    X_test = pd.DataFrame(
        [
            [3, 0, 3, 1],
            [22, 20, 2, 1],
            [18, 15, 3, 9],
            [10, 3, 7, 2],
        ],
        columns=list(FEATURE_COLUMNS),
        index=[100, 101, 102, 103],
    )
    y_test = pd.Series([0, 1, 1, 1], index=X_test.index, name="label")
    test_metadata = pd.DataFrame(
        [
            ["2026-01-01 08:00:00", "192.0.2.10", "Normal"],
            ["2026-01-01 08:05:00", "192.0.2.11", "Brute Force"],
            ["2026-01-01 08:10:00", "192.0.2.12", "Password Spraying"],
            ["2026-01-01 08:15:00", "192.0.2.13", "Abnormal Login Behavior"],
        ],
        columns=["timestamp", "source_ip", "attack_type"],
        index=X_test.index,
    )
    return X_train, X_train_normal, X_test, y_train, y_test, test_metadata


class TestDashboardUnitHelpers(unittest.TestCase):
    """Nhóm A: Kiểm thử đơn vị cho tầng validation, metrics adapter, bảng kết quả, bộ lọc và biểu đồ."""

    def test_validate_prepared_data_happy_path_and_errors(self) -> None:
        prepared = _make_sample_prepared_tuple()
        validated = validate_prepared_data(prepared)
        self.assertEqual(len(validated), 6)

        # Sai số phần tử tuple
        with self.assertRaises(ValueError):
            validate_prepared_data(prepared[:5])

        # Rò rỉ cột label vào X_test
        X_train, X_train_normal, X_test, y_train, y_test, test_metadata = prepared
        leaked_test = X_test.copy()
        leaked_test["label"] = y_test
        with self.assertRaises(ValueError):
            validate_prepared_data((X_train, X_train_normal, leaked_test, y_train, y_test, test_metadata))

        # Rò rỉ cột attack_type vào X_train
        leaked_train = X_train.copy()
        leaked_train["attack_type"] = "Normal"
        with self.assertRaises(ValueError):
            validate_prepared_data((leaked_train, X_train_normal, X_test, y_train, y_test, test_metadata))

        # Lệch index giữa X_test và test_metadata
        misaligned_meta = test_metadata.copy()
        misaligned_meta.index = [0, 1, 2, 3]
        with self.assertRaises(ValueError):
            validate_prepared_data((X_train, X_train_normal, X_test, y_train, y_test, misaligned_meta))

        # Nhãn ngoài {0, 1}
        bad_y = y_test.copy()
        bad_y.iloc[0] = 2
        with self.assertRaises(ValueError):
            validate_prepared_data((X_train, X_train_normal, X_test, y_train, bad_y, test_metadata))

        # Giá trị âm trong feature frame
        neg_test = X_test.copy()
        neg_test.iloc[0, 0] = -1
        with self.assertRaises(ValueError):
            validate_prepared_data((X_train, X_train_normal, neg_test, y_train, y_test, test_metadata))

        # Giá trị NaN trong feature frame
        nan_test = X_test.copy().astype(float)
        nan_test.iloc[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            validate_prepared_data((X_train, X_train_normal, nan_test, y_train, y_test, test_metadata))

        # Nhãn dạng bool phải bị từ chối
        bool_y = y_test.astype(bool)
        with self.assertRaises(ValueError):
            validate_prepared_data((X_train, X_train_normal, X_test, y_train, bool_y, test_metadata))

    def test_compute_detection_metrics_exact_and_zero_division(self) -> None:
        y_true = pd.Series([0, 0, 1, 1, 1], index=[0, 1, 2, 3, 4])
        y_pred = pd.Series([0, 1, 1, 1, 0], index=[0, 1, 2, 3, 4])
        # TN=1, FP=1, FN=1, TP=2 -> Acc=0.6, Prec=2/3, Rec=2/3, F1=2/3
        metrics = compute_detection_metrics(y_true, y_pred, detector_name="TestDetector")
        self.assertEqual(metrics.tn, 1)
        self.assertEqual(metrics.fp, 1)
        self.assertEqual(metrics.fn, 1)
        self.assertEqual(metrics.tp, 2)
        self.assertEqual(metrics.confusion_matrix, [[1, 1], [1, 2]])
        self.assertAlmostEqual(metrics.accuracy, 0.6, places=6)
        self.assertAlmostEqual(metrics.precision, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.recall, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.f1_score, 2.0 / 3.0, places=6)

        # Trường hợp không có dự đoán dương -> zero_division=0 không gây lỗi
        all_zero_pred = pd.Series([0, 0, 0, 0, 0], index=y_true.index)
        zero_metrics = compute_detection_metrics(y_true, all_zero_pred, detector_name="ZeroPred")
        self.assertEqual(zero_metrics.precision, 0.0)
        self.assertEqual(zero_metrics.recall, 0.0)
        self.assertEqual(zero_metrics.f1_score, 0.0)

        # Nhãn dự đoán không hợp lệ -> ValueError
        bad_pred = pd.Series([0, 1, 2, 0, 1], index=y_true.index)
        with self.assertRaises(ValueError):
            compute_detection_metrics(y_true, bad_pred, detector_name="BadPred")

        # Lệch index giữa y_true và y_pred -> ValueError
        misaligned_pred = pd.Series([0, 1, 1, 1, 0], index=[10, 11, 12, 13, 14])
        with self.assertRaises(ValueError):
            compute_detection_metrics(y_true, misaligned_pred, detector_name="Misaligned")

    def test_classify_outcome_and_build_table_alignment(self) -> None:
        self.assertEqual(classify_outcome(1, 1), "TP")
        self.assertEqual(classify_outcome(0, 1), "FP")
        self.assertEqual(classify_outcome(1, 0), "FN")
        self.assertEqual(classify_outcome(0, 0), "TN")

        _, _, X_test, _, y_test, test_metadata = _make_sample_prepared_tuple()
        sig_res = pd.DataFrame(
            {
                "signature_prediction": [0, 1, 1, 0],
                "signature_reason": [
                    "Normal login behavior",
                    "Brute Force detected",
                    "Password Spraying detected",
                    "Normal login behavior",
                ],
            },
            index=X_test.index,
        )
        table = build_test_results_table(
            X_test=X_test,
            y_test=y_test,
            test_metadata=test_metadata,
            signature_result=sig_res,
            anomaly_result=None,
        )
        self.assertEqual(table["row_id"].tolist(), [0, 1, 2, 3])
        self.assertEqual(table["signature_outcome"].tolist(), ["TN", "TP", "TP", "FN"])
        self.assertNotIn("anomaly_prediction", table.columns)
        self.assertNotIn("anomaly_score", table.columns)

        # Lệch index ở signature_result -> phải báo lỗi alignment thay vì âm thầm reindex
        bad_sig = sig_res.copy()
        bad_sig.index = [0, 1, 2, 3]
        with self.assertRaises(ValueError):
            build_test_results_table(
                X_test=X_test,
                y_test=y_test,
                test_metadata=test_metadata,
                signature_result=bad_sig,
            )

    def test_filter_events_bilingual_and_immutability(self) -> None:
        _, _, X_test, _, y_test, test_metadata = _make_sample_prepared_tuple()
        sig_res = detect_intrusions(X_test.copy())
        table = build_test_results_table(X_test, y_test, test_metadata, signature_result=sig_res)
        original_snapshot = table.copy(deep=True)

        # Kiểm tra cả key tiếng Anh và key tiếng Việt cho view_mode
        flagged_en = filter_events(table, view_mode="Flagged Attacks")
        flagged_vi = filter_events(table, view_mode="Sự kiện bị gắn cờ (Attack)")
        self.assertEqual(len(flagged_en), 2)
        self.assertTrue(flagged_en.equals(flagged_vi))

        fn_en = filter_events(table, view_mode="False Negatives (FN)")
        fn_vi = filter_events(table, view_mode="Bỏ sót tấn công (FN)")
        self.assertEqual(len(fn_en), 1)
        self.assertTrue(fn_en.equals(fn_vi))
        self.assertEqual(fn_vi["actual_attack_type"].iloc[0], "Abnormal Login Behavior")

        all_vi = filter_events(table, view_mode="Tất cả sự kiện Test")
        self.assertEqual(len(all_vi), 4)

        # Đảm bảo filter_events không làm biến đổi bảng gốc
        pd.testing.assert_frame_equal(table, original_snapshot)

    def test_charts_and_correlation_helpers(self) -> None:
        _, _, X_test, _, y_test, test_metadata = _make_sample_prepared_tuple()
        sig_res = detect_intrusions(X_test.copy())
        table = build_test_results_table(X_test, y_test, test_metadata, signature_result=sig_res)
        metrics = compute_detection_metrics(y_test, sig_res["signature_prediction"], "Signature Detector")
        corr = compute_test_correlation_matrix(table)
        breakdown = compute_attack_type_breakdown(table)

        # Không được vẽ biểu đồ so sánh 2 series khi mới có 0 hoặc 1 detector
        self.assertIsNone(plot_metrics_comparison([]))
        self.assertIsNone(plot_metrics_comparison([metrics]))

        figures = [
            plot_split_overview(2, 2, 1, 3),
            plot_test_class_distribution(1, 3),
            plot_attack_type_distribution({"Normal": 1, "Brute Force": 1, "Password Spraying": 1, "Abnormal Login Behavior": 1}),
            plot_feature_distributions(table),
            plot_feature_boxplots_by_attack_type(table),
            plot_behavior_scatter(table),
            plot_correlation_heatmap(corr),
            plot_signature_reason_distribution(table),
            plot_confusion_matrix(metrics.confusion_matrix, metrics.detector_name),
            plot_single_detector_metrics(metrics),
            plot_metrics_comparison([metrics, metrics]),
            plot_attack_type_detection_breakdown(breakdown),
        ]
        for fig in figures:
            self.assertIsInstance(fig, Figure)
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            self.assertGreater(len(buf.getvalue()), 1000)

        # Kiểm tra xử lý dữ liệu rỗng an toàn trên các hàm biểu đồ
        empty_df = table.iloc[0:0].copy()
        empty_figs = [
            plot_test_class_distribution(0, 0),
            plot_attack_type_distribution({}),
            plot_feature_distributions(empty_df),
            plot_feature_boxplots_by_attack_type(empty_df),
            plot_behavior_scatter(empty_df),
            plot_correlation_heatmap(pd.DataFrame()),
            plot_signature_reason_distribution(empty_df),
            plot_attack_type_detection_breakdown(empty_df),
        ]
        for fig in empty_figs:
            self.assertIsInstance(fig, Figure)

    def test_pipeline_stops_dependents_on_missing_data(self) -> None:
        with patch("modules.data_processor.prepare_data", side_effect=FileNotFoundError("Missing test.csv")):
            failed_state = run_dashboard_pipeline()
        self.assertEqual(failed_state.data_status.status, STATUS_FAILED)
        self.assertEqual(failed_state.signature_status.status, STATUS_FAILED)
        self.assertEqual(failed_state.anomaly_status.status, STATUS_FAILED)
        self.assertIsNone(failed_state.results_df)
        self.assertIsNone(failed_state.signature_metrics)
        self.assertIsNone(failed_state.anomaly_metrics)


class TestDashboardRealIntegration(unittest.TestCase):
    """Nhóm B, C, D: Kiểm thử tích hợp trên dữ liệu CSV thật và các module trong repository."""

    def test_real_data_processor_integration(self) -> None:
        prepared = prepare_data()
        X_train, X_train_normal, X_test, y_train, y_test, test_metadata = validate_prepared_data(prepared)
        self.assertEqual(len(X_train), 7000)
        self.assertEqual(len(X_train_normal), 4900)
        self.assertEqual(len(X_test), 3000)
        self.assertEqual(list(X_test.columns), list(FEATURE_COLUMNS))
        self.assertNotIn("label", X_test.columns)
        self.assertNotIn("attack_type", X_test.columns)
        self.assertEqual(y_test.value_counts().to_dict(), {0: 2100, 1: 900})
        self.assertTrue(X_test.index.equals(test_metadata.index))
        self.assertTrue(X_train_normal.equals(X_train.loc[y_train == 0]))

    def test_real_signature_detector_integration(self) -> None:
        _, _, X_test, _, _, _ = validate_prepared_data(prepare_data())
        sig_out = detect_intrusions(X_test.copy())
        self.assertEqual(len(sig_out), 3000)
        self.assertTrue(sig_out.index.equals(X_test.index))
        self.assertEqual(set(sig_out.columns), {"signature_prediction", "signature_reason"})
        self.assertFalse(sig_out.isnull().any().any())
        self.assertTrue(set(sig_out["signature_prediction"].unique()).issubset({0, 1}))

    def test_full_pipeline_and_pending_gates(self) -> None:
        state = run_dashboard_pipeline()
        self.assertEqual(state.data_status.status, STATUS_READY)
        self.assertEqual(state.signature_status.status, STATUS_READY)
        self.assertIsNotNone(state.results_df)
        self.assertEqual(state.results_df.shape, (3000, 12))

        # Xác nhận số liệu thực nghiệm Signature Detector trên tập Test
        self.assertIsNotNone(state.signature_metrics)
        assert state.signature_metrics is not None
        self.assertEqual(state.signature_metrics.tn, 2100)
        self.assertEqual(state.signature_metrics.fp, 0)
        self.assertEqual(state.signature_metrics.fn, 153)
        self.assertEqual(state.signature_metrics.tp, 747)
        self.assertEqual(
            state.signature_metrics.tn + state.signature_metrics.fp + state.signature_metrics.fn + state.signature_metrics.tp,
            3000,
        )
        self.assertAlmostEqual(state.signature_metrics.accuracy, 0.949, places=4)
        self.assertAlmostEqual(state.signature_metrics.precision, 1.0, places=4)
        self.assertAlmostEqual(state.signature_metrics.recall, 0.83, places=4)

        # Kiểm tra cổng PENDING cho Anomaly (schema mismatch được phát hiện rõ ràng, không chạy sai schema)
        anom_status, anom_res = check_anomaly_integration(state.X_train_normal, state.X_test)
        self.assertEqual(anom_status.status, STATUS_PENDING)
        self.assertIsNone(anom_res)
        self.assertEqual(state.anomaly_status.status, STATUS_PENDING)
        self.assertIn("chưa tương thích", state.anomaly_status.message.lower())
        self.assertIsNone(state.anomaly_metrics)

        eval_status = check_evaluation_module()
        self.assertEqual(eval_status.status, STATUS_PENDING)
        self.assertEqual(state.evaluation_status.status, STATUS_PENDING)


class TestStreamlitAppSmoke(unittest.TestCase):
    """Nhóm E: Smoke test giao diện Streamlit app.py bằng AppTest."""

    def test_app_renders_and_filters_without_exception(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Lỗi khi khởi chạy app.py: {at.exception}")

        # Kiểm tra tiêu đề, 4 tab và 5 KPI chính
        self.assertEqual(len(at.title), 1)
        self.assertIn("Phân tích Phát hiện Xâm nhập", at.title[0].value)
        self.assertEqual(len(at.tabs), 4)
        self.assertEqual(len(at.metric), 5)

        metric_map = {m.label: m.value for m in at.metric}
        self.assertEqual(metric_map["Tổng bản ghi Train"], "7,000")
        self.assertEqual(metric_map["Tổng bản ghi Test"], "3,000")
        self.assertEqual(metric_map["Attack thực tế (Test)"], "900")
        self.assertEqual(metric_map["Signature gắn cờ"], "747")
        self.assertEqual(metric_map["Anomaly gắn cờ"], "Chưa khả dụng (Pending)")

        # Thử đổi radio biểu đồ phân phối và đổi bộ lọc View Mode sang FN rồi sang FP (kết quả rỗng)
        at.radio[0].set_value("Hiển thị cả hai biểu đồ").run()
        self.assertEqual(len(at.exception), 0)

        at.selectbox[0].set_value("Signature: Bỏ sót tấn công (FN)").run()
        self.assertEqual(len(at.exception), 0)

        at.selectbox[0].set_value("Signature: Cảnh báo giả (FP)").run()
        self.assertEqual(len(at.exception), 0)

        # Thử nhấn nút Chạy lại Pipeline
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)


if __name__ == "__main__":
    unittest.main()
