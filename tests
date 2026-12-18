"""Kiểm thử module Anomaly-based Detection (Isolation Forest)."""

import unittest

import numpy as np
import pandas as pd

from modules.anomaly_detector import (
    FEATURE_COLUMNS,
    detect_anomalies,
    run_anomaly_detection,
    train_anomaly_detector,
)
from modules.data_processor import prepare_data


class TestAnomalyDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.X_train,
            cls.X_train_normal,
            cls.X_test,
            cls.y_train,
            cls.y_test,
            cls.meta,
        ) = prepare_data()

    def test_train_uses_only_normal_records(self):
        normal_count = int((self.y_train == 0).sum())
        self.assertEqual(len(self.X_train_normal), normal_count)
        self.assertLess(len(self.X_train_normal), len(self.X_train))

    def test_ground_truth_not_in_features(self):
        self.assertEqual(list(self.X_train_normal.columns), FEATURE_COLUMNS)
        for col in ("label", "attack_type"):
            self.assertNotIn(col, FEATURE_COLUMNS)

    def test_output_format_and_order(self):
        _, res = run_anomaly_detection(self.X_train_normal, self.X_test)
        self.assertEqual(list(res.columns), ["anomaly_prediction", "anomaly_score"])
        self.assertTrue(res.index.equals(self.X_test.index))
        self.assertTrue(set(res["anomaly_prediction"].unique()) <= {0, 1})

    def test_deterministic(self):
        _, r1 = run_anomaly_detection(self.X_train_normal, self.X_test)
        _, r2 = run_anomaly_detection(self.X_train_normal, self.X_test)
        self.assertTrue(np.array_equal(r1["anomaly_prediction"], r2["anomaly_prediction"]))

    def test_higher_score_means_more_anomalous(self):
        _, res = run_anomaly_detection(self.X_train_normal, self.X_test)
        mean_attack = res.loc[self.y_test == 1, "anomaly_score"].mean()
        mean_normal = res.loc[self.y_test == 0, "anomaly_score"].mean()
        self.assertGreater(mean_attack, mean_normal)

    def test_input_guards(self):
        with self.assertRaises(ValueError):
            train_anomaly_detector(self.X_train_normal, contamination=0.8)
        model = train_anomaly_detector(self.X_train_normal)
        with self.assertRaises(ValueError):
            detect_anomalies(model, self.X_test.drop(columns=["unique_accounts"]))
        bad = self.X_test.copy()
        bad.iloc[0, 0] = -1
        with self.assertRaises(ValueError):
            detect_anomalies(model, bad)
        with self.assertRaises(ValueError):
            detect_anomalies(model, self.X_test.iloc[0:0])


if __name__ == "__main__":
    unittest.main()
