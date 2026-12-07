"""Tests for practical 15b, variant 15: orange juice retail demand conformal intervals."""

from __future__ import annotations

import unittest

from breast_cancer_labs.labs.lab15b_prediction_intervals import (
    chronological_week_split,
    load_orange_juice_demand,
)


class Lab15bDemandTests(unittest.TestCase):
    def test_oj_dataset_has_real_observations_and_recovered_units(self):
        data = load_orange_juice_demand()
        self.assertEqual(len(data), 28947)
        self.assertGreaterEqual(len(data), 100)
        self.assertTrue((data["units"] >= 1).all())
        self.assertTrue(set(data["feat"].unique()).issubset({0, 1}))
        self.assertTrue((data["price"] > 0).all())

    def test_chronological_week_split_has_no_overlap_or_leakage(self):
        data = load_orange_juice_demand()
        train_df, cal_df, test_df = chronological_week_split(data)
        self.assertEqual(len(train_df) + len(cal_df) + len(test_df), len(data))
        self.assertLess(train_df["week"].max(), cal_df["week"].min())
        self.assertLess(cal_df["week"].max(), test_df["week"].min())


if __name__ == "__main__":
    unittest.main()
