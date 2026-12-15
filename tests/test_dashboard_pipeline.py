"""
Bộ kiểm thử đơn vị và tích hợp toàn diện cho Đề tài 7:
Data Processor, Signature Detector, Anomaly Detector, Evaluation,
Dashboard Pipeline, Charts, CSV Export và Streamlit AppTest.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import unittest

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import app as dashboard_app
from dashboard.charts import (
    plot_anomaly_score_distribution,
    plot_attack_type_detection_breakdown,
    plot_attack_type_distribution,
    plot_behavior_scatter,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_disagreement_summary,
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
    STATUS_READY,
    check_evaluation_module,
    compute_agreement_matrix,
    compute_attack_type_breakdown,
    compute_data_audit_summary,
    compute_detection_metrics,
    compute_disagreement_summary,
    compute_hybrid_or_metrics,
    compute_signature_rule_overlap_count,
    compute_test_correlation_matrix,
    filter_events,
    run_anomaly_integration,
    run_dashboard_pipeline,
    validate_prepared_data,
)
from evaluation.evaluation import compare_detectors, evaluate_detector
from modules.anomaly_detector import (
    detect_anomalies,
    run_anomaly_detection,
    train_anomaly_detector,
)
from modules.data_processor import (
    load_datasets,
    prepare_data,
    validate_dataset,
)
from modules.signature_detector import REQUIRED_FEATURES, detect_intrusions


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CoreModulesTests(unittest.TestCase):
    """Kiểm thử đơn vị trực tiếp từng module Data Processor, Signature, Anomaly và Evaluation."""

    def test_data_processor_validation_overlap_and_audit(self) -> None:
        train_df, test_df = load_datasets()
        self.assertTrue(validate_dataset(train_df, "train"))
        self.assertTrue(validate_dataset(test_df, "test"))

        X_train, X_train_normal, X_test, y_train, y_test, test_metadata = prepare_data()
        quality = compute_data_audit_summary(X_train, X_test, y_train, y_test)
        self.assertEqual(quality["train_full_duplicates"], 0)
        self.assertEqual(quality["test_full_duplicates"], 0)
        self.assertEqual(quality["train_test_exact_overlap"], 0)

        self.assertTrue((y_train.loc[X_train_normal.index] == 0).all())
        self.assertEqual(list(X_train.columns), list(FEATURE_COLUMNS))
        self.assertEqual(list(X_test.columns), list(FEATURE_COLUMNS))
        self.assertNotIn("label", X_test.columns)
        self.assertNotIn("attack_type", X_test.columns)
        self.assertTrue(X_test.index.equals(y_test.index))
        self.assertTrue(X_test.index.equals(test_metadata.index))

        bad_inf = train_df.head(5).copy()
        bad_inf["total_attempts"] = np.inf
        with self.assertRaises(ValueError):
            validate_dataset(bad_inf, "bad_inf")

        bad_bool = train_df.head(5).copy()
        bad_bool["label"] = [True, False, True, False, True]
        with self.assertRaises(ValueError):
            validate_dataset(bad_bool, "bad_bool")

    def test_signature_detector_rules_priority_and_guards(self) -> None:
        # Mẫu 0: đồng thời thỏa Brute Force (failed>=10 & fr>=0.8) và Password Spraying (acc>=5 & fr>=0.6)
        # => giữ ưu tiên Password Spraying detected
        # Mẫu 1: chỉ Brute Force
        # Mẫu 2: chỉ Abnormal Login Behavior
        # Mẫu 3: Normal với total_attempts == 0 (chia 0 an toàn)
        df = pd.DataFrame(
            [
                [15, 13, 2, 7],
                [20, 19, 1, 1],
                [20, 2, 18, 2],
                [0, 0, 0, 1],
            ],
            columns=REQUIRED_FEATURES,
            index=[10, 20, 30, 40],
        )
        res = detect_intrusions(df)
        self.assertTrue(res.index.equals(df.index))
        self.assertEqual(res["signature_prediction"].tolist(), [1, 1, 1, 0])
        self.assertEqual(
            res["signature_reason"].tolist(),
            [
                "Password Spraying detected",
                "Brute Force detected",
                "Abnormal Login Behavior detected",
                "Normal login behavior",
            ],
        )

        with self.assertRaises(ValueError):
            detect_intrusions(df.iloc[0:0])

        bad_neg = df.copy()
        bad_neg.iloc[0, 0] = -1
        with self.assertRaises(ValueError):
            detect_intrusions(bad_neg)

    def test_anomaly_detector_deterministic_and_guards(self) -> None:
        X_train, X_train_normal, X_test, y_train, y_test, _ = prepare_data()
        _, res1 = run_anomaly_detection(X_train_normal, X_test)
        _, res2 = run_anomaly_detection(X_train_normal, X_test)
        pd.testing.assert_frame_equal(res1, res2)

        with self.assertRaises(ValueError):
            train_anomaly_detector(X_train_normal, contamination=0.8)

        bad_neg = X_test.head(5).copy()
        bad_neg["failed_attempts"] = -1
        model = train_anomaly_detector(X_train_normal)
        with self.assertRaises(ValueError):
            detect_anomalies(model, bad_neg)

    def test_evaluation_boundary_cases_and_independent_cm_verification(self) -> None:
        # Case chỉ có lớp Normal, dự đoán toàn 0
        res_all_norm = evaluate_detector([0, 0, 0], [0, 0, 0], "AllNorm")
        self.assertEqual(res_all_norm["tn"], 3)
        self.assertEqual(res_all_norm["fp"], 0)
        self.assertEqual(res_all_norm["fn"], 0)
        self.assertEqual(res_all_norm["tp"], 0)
        self.assertEqual(res_all_norm["fpr"], 0.0)
        self.assertEqual(res_all_norm["precision"], 0.0)
        self.assertEqual(res_all_norm["recall"], 0.0)

        # Case chỉ có lớp Attack, dự đoán toàn 1
        res_all_atk = evaluate_detector([1, 1, 1, 1], [1, 1, 1, 1], "AllAtk")
        self.assertEqual(res_all_atk["tp"], 4)
        self.assertEqual(res_all_atk["fpr"], 0.0)
        self.assertEqual(res_all_atk["precision"], 1.0)
        self.assertEqual(res_all_atk["recall"], 1.0)

        # Case kiểm tra độc lập công thức từ Confusion Matrix
        y_t = [0, 0, 0, 0, 1, 1, 1, 1]
        y_p = [0, 1, 0, 0, 1, 1, 0, 1]  # TN=3, FP=1, FN=1, TP=3
        res_mix = evaluate_detector(y_t, y_p, "Mix")
        self.assertEqual((res_mix["tn"], res_mix["fp"], res_mix["fn"], res_mix["tp"]), (3, 1, 1, 3))
        self.assertAlmostEqual(res_mix["precision"], 3 / 4, places=6)
        self.assertAlmostEqual(res_mix["recall"], 3 / 4, places=6)
        self.assertAlmostEqual(res_mix["fpr"], 1 / 4, places=6)
        self.assertAlmostEqual(res_mix["accuracy"], 6 / 8, places=6)

        cmp_dict = compare_detectors(y_t, y_p, [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertIn("FPR", cmp_dict["comparison"].columns)
        self.assertEqual(len(cmp_dict["comparison"]), 2)

        with self.assertRaises(ValueError):
            evaluate_detector([True, False], [1, 0])


class DashboardPipelineTests(unittest.TestCase):
    """Kiểm thử pipeline 4 module, audit dữ liệu, Hybrid OR và bộ lọc."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.state = run_dashboard_pipeline()
        cls.prepared = prepare_data()

    def test_all_four_modules_are_ready(self) -> None:
        self.assertEqual(self.state.data_status.status, STATUS_READY)
        self.assertEqual(self.state.signature_status.status, STATUS_READY)
        self.assertEqual(self.state.anomaly_status.status, STATUS_READY)
        self.assertEqual(self.state.evaluation_status.status, STATUS_READY)

    def test_integration_checks_report_ready(self) -> None:
        _, X_train_normal, X_test, _, _, _ = self.prepared
        anom_status, anom_df = run_anomaly_integration(X_train_normal, X_test)
        eval_status = check_evaluation_module()

        self.assertEqual(anom_status.status, STATUS_READY)
        self.assertIsNotNone(anom_df)
        self.assertIn("anomaly_prediction", anom_df.columns)
        self.assertIn("anomaly_score", anom_df.columns)
        self.assertTrue(anom_df.index.equals(X_test.index))
        self.assertEqual(eval_status.status, STATUS_READY)

    def test_dataset_summary_audit_and_separability_by_construction(self) -> None:
        summary = self.state.dataset_summary
        results_df = self.state.results_df
        self.assertIsNotNone(summary)
        self.assertIsNotNone(results_df)

        self.assertEqual(summary.train_rows, 7000)
        self.assertEqual(summary.train_normal_rows, 4900)
        self.assertEqual(summary.train_attack_rows, 2100)
        self.assertEqual(summary.test_rows, 3000)
        self.assertEqual(summary.test_normal_rows, 2100)
        self.assertEqual(summary.test_attack_rows, 900)
        self.assertAlmostEqual(summary.test_attack_rate, 0.3, places=6)

        audit = compute_data_audit_summary(
            self.state.X_train,
            self.state.X_test,
            self.state.y_train,
            self.state.y_test,
        )
        self.assertEqual(audit["train_test_exact_overlap"], 0)
        self.assertAlmostEqual(audit["train_ge8_accuracy"], 1.0, places=6)
        self.assertAlmostEqual(audit["test_ge8_accuracy"], 1.0, places=6)
        self.assertEqual(compute_signature_rule_overlap_count(results_df), 159)

        self.assertEqual(results_df.shape, (3000, 16))
        self.assertFalse(results_df.isnull().any().any())

    def test_metrics_match_official_evaluation_and_hybrid_or(self) -> None:
        results_df = self.state.results_df
        y_true = results_df["actual_label"]
        sig = self.state.signature_metrics
        anom = self.state.anomaly_metrics
        self.assertIsNotNone(sig)
        self.assertIsNotNone(anom)

        for metrics, pred_col in (
            (sig, "signature_prediction"),
            (anom, "anomaly_prediction"),
        ):
            ref = evaluate_detector(y_true, results_df[pred_col], detector_name=metrics.detector_name)
            self.assertAlmostEqual(metrics.accuracy, ref["accuracy"], places=6)
            self.assertAlmostEqual(metrics.precision, ref["precision"], places=6)
            self.assertAlmostEqual(metrics.recall, ref["recall"], places=6)
            self.assertAlmostEqual(metrics.f1_score, ref["f1_score"], places=6)
            self.assertEqual(metrics.confusion_matrix, ref["confusion_matrix"].tolist())

            self.assertEqual(metrics.tp + metrics.fp + metrics.fn + metrics.tn, 3000)
            self.assertAlmostEqual(metrics.precision, metrics.tp / (metrics.tp + metrics.fp), places=6)
            self.assertAlmostEqual(metrics.tpr, metrics.tp / (metrics.tp + metrics.fn), places=6)
            self.assertAlmostEqual(metrics.fpr, metrics.fp / (metrics.fp + metrics.tn), places=6)

        or_metrics = compute_hybrid_or_metrics(results_df)
        self.assertIsNotNone(or_metrics)
        self.assertEqual((or_metrics.tn, or_metrics.fp, or_metrics.fn, or_metrics.tp), (1987, 113, 36, 864))
        self.assertAlmostEqual(or_metrics.precision, 864 / (864 + 113), places=6)
        self.assertAlmostEqual(or_metrics.recall, 864 / 900, places=6)
        self.assertAlmostEqual(or_metrics.fpr, 113 / 2100, places=6)

    def test_breakdown_and_at_least_three_disagreement_cases(self) -> None:
        results_df = self.state.results_df
        bd = compute_attack_type_breakdown(results_df)
        self.assertEqual(int(bd["total_records"].sum()), 3000)
        self.assertIn("anomaly_flagged_count", bd.columns)
        self.assertIn("either_flagged_rate_pct", bd.columns)

        ag = compute_agreement_matrix(results_df)
        self.assertEqual(int(ag.loc["Tổng", "Tổng"]), 3000)

        ds = compute_disagreement_summary(results_df)
        self.assertEqual(int(ds["count"].sum()), 3000)

        case_1 = filter_events(results_df, view_mode="Bất đồng 1: Chỉ Anomaly bắt được (Sig FN, Anom TP)")
        case_2 = filter_events(results_df, view_mode="Bất đồng 2: Chỉ Signature bắt được (Sig TP, Anom FN)")
        case_3 = filter_events(results_df, view_mode="Bất đồng 3: Anomaly báo nhầm trên Normal (Sig TN, Anom FP)")
        all_disagree = filter_events(results_df, view_mode="Tất cả ca bất đồng (Signature != Anomaly)")
        both_fn = filter_events(results_df, view_mode="Bỏ sót kép: Cả hai không bắt được (Sig FN, Anom FN)")

        self.assertGreater(len(case_1), 0)
        self.assertGreater(len(case_2), 0)
        self.assertGreater(len(case_3), 0)
        self.assertEqual(len(all_disagree), len(case_1) + len(case_2) + len(case_3))
        self.assertEqual(len(both_fn), self.state.signature_metrics.fn - len(case_1))

    def test_filter_events_with_anomaly_score_and_non_mutation(self) -> None:
        results_df = self.state.results_df
        snapshot = results_df.copy(deep=True)

        anom_fp = filter_events(results_df, view_mode="Anomaly: Cảnh báo giả (FP)")
        self.assertGreater(len(anom_fp), 0)
        self.assertTrue((anom_fp["anomaly_outcome"] == "FP").all())

        scored = filter_events(
            results_df,
            view_mode="Tất cả sự kiện Test",
            anomaly_score_range=(0.05, 0.5),
        )
        self.assertGreater(len(scored), 0)
        self.assertTrue(((scored["anomaly_score"] >= 0.05) & (scored["anomaly_score"] <= 0.5)).all())

        pd.testing.assert_frame_equal(results_df, snapshot)

    def test_validation_guards_reject_leakage_and_invalid_inputs(self) -> None:
        X_train, X_train_normal, X_test, y_train, y_test, test_metadata = self.prepared

        leaked_X = X_test.copy()
        leaked_X["label"] = 1
        with self.assertRaises(ValueError):
            validate_prepared_data((X_train, X_train_normal, leaked_X, y_train, y_test, test_metadata))

        bad_bool = pd.Series([True, False], index=[0, 1])
        with self.assertRaises(ValueError):
            compute_detection_metrics(pd.Series([1, 0], index=[0, 1]), bad_bool, "BadDetector")


class DashboardChartsTests(unittest.TestCase):
    """Kiểm thử khả năng vẽ của toàn bộ biểu đồ mà không lỗi hay cảnh báo."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.state = run_dashboard_pipeline()

    def test_all_charts_render_cleanly(self) -> None:
        s = self.state.dataset_summary
        results_df = self.state.results_df
        sig = self.state.signature_metrics
        anom = self.state.anomaly_metrics
        bd = compute_attack_type_breakdown(results_df)
        ds = compute_disagreement_summary(results_df)
        corr = compute_test_correlation_matrix(results_df)

        figs = [
            plot_split_overview(s.train_normal_rows, s.train_attack_rows, s.test_normal_rows, s.test_attack_rows),
            plot_test_class_distribution(s.test_normal_rows, s.test_attack_rows),
            plot_attack_type_distribution(s.test_attack_type_counts),
            plot_feature_distributions(results_df),
            plot_feature_boxplots_by_attack_type(results_df),
            plot_behavior_scatter(results_df),
            plot_correlation_heatmap(corr),
            plot_signature_reason_distribution(results_df),
            plot_confusion_matrix(sig.confusion_matrix, sig.detector_name),
            plot_confusion_matrix(anom.confusion_matrix, anom.detector_name),
            plot_single_detector_metrics(sig),
            plot_metrics_comparison([sig, anom]),
            plot_attack_type_detection_breakdown(bd),
            plot_anomaly_score_distribution(results_df),
            plot_disagreement_summary(ds),
        ]
        for fig in figs:
            self.assertIsNotNone(fig)
            self.assertGreater(len(fig.axes), 0)
            plt.close(fig)

        self.assertIsNone(plot_metrics_comparison([sig]))


class DashboardAppUITests(unittest.TestCase):
    """Kiểm thử giao diện app.py qua Streamlit AppTest và xuất CSV."""

    def test_no_legacy_question_headings_in_app_source(self) -> None:
        app_text = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("Câu hỏi", app_text)

    def test_csv_export_helper_uses_utf8_bom_and_aligned_rows(self) -> None:
        state = run_dashboard_pipeline()
        sample = filter_events(
            state.results_df,
            view_mode="Tất cả ca bất đồng (Signature != Anomaly)",
        )
        raw_bytes = dashboard_app._to_csv_bytes(sample)
        self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))
        parsed = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
        self.assertEqual(len(parsed), len(sample))
        self.assertEqual(list(parsed.columns), list(sample.columns))
        self.assertEqual(parsed["row_id"].tolist(), sample["row_id"].tolist())

    def test_streamlit_apptest_tabs_and_interactive_filters(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45)
        at.run()
        self.assertEqual(len(at.exception), 0, msg=f"Streamlit exceptions: {at.exception}")

        tab_labels = [t.label for t in at.tabs]
        self.assertEqual(len(tab_labels), 5)
        self.assertIn("Chuẩn bị Dữ liệu", tab_labels[0])
        self.assertIn("Đánh giá & So sánh", tab_labels[1])
        self.assertIn("Disagreement Demo", tab_labels[2])
        self.assertIn("Xuất CSV", tab_labels[3])
        self.assertIn("Lý thuyết", tab_labels[4])

        view_box = next(sb for sb in at.selectbox if sb.key == "exp_view_mode")
        view_box.select("Tất cả ca bất đồng (Signature != Anomaly)")
        case_box = next(sb for sb in at.selectbox if sb.key == "disagree_case_select")
        case_box.select("Bất đồng 3: Anomaly báo nhầm trên Normal (Sig TN, Anom FP)")
        p_slider = next(sl for sl in at.slider if sl.key == "base_rate_slider")
        p_slider.set_value(2.5)
        at.run()

        self.assertEqual(len(at.exception), 0, msg=f"Streamlit interaction exceptions: {at.exception}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
