import unittest

import numpy as np

from threshold_analysis import (box_iou, match_predictions, counts, aggregate,
                                summarize_model, miss_details)


class ThresholdTests(unittest.TestCase):
    def setUp(self):
        self.gt = np.array([[0, 0, 0, 10, 10], [1, 20, 20, 30, 30]])
        self.pred = np.array([
            [0, .8, 0, 0, 10, 10],
            [0, .7, 0, 0, 10, 10],       # duplicate: FP
            [1, .2, 20, 20, 30, 30],
            [0, .9, 20, 20, 30, 30],     # wrong class: FP
        ])
        self.record = {"image": "example.jpg", "gt": self.gt,
                       "pred": self.pred, "matched": match_predictions(self.gt, self.pred)}

    def test_iou(self):
        self.assertAlmostEqual(box_iou([0,0,10,10], [[5,0,15,10]])[0], 1/3)

    def test_class_and_duplicate_matching(self):
        np.testing.assert_array_equal(self.record["matched"], [0, -1, 1, -1])

    def test_threshold_counts(self):
        out = aggregate(counts([self.record], .7, 2), 1)
        self.assertEqual((out["tp"], out["fp"], out["fn"]), (1, 2, 1))
        out = aggregate(counts([self.record], .1, 2), 1)
        self.assertEqual((out["tp"], out["fp"], out["fn"]), (2, 2, 0))

    def test_background_false_positives(self):
        gt = np.empty((0, 5))
        pred = self.pred[:1]
        bg = {"image": "bg.jpg", "gt": gt, "pred": pred,
              "matched": match_predictions(gt, pred)}
        out = aggregate(counts([bg], .7, 2), 1)
        self.assertEqual((out["tp"], out["fp"], out["background_fp"],
                          out["background_images_with_fp"]), (0, 1, 1, 1))

    def test_low_confidence_diagnosis(self):
        misses = miss_details([self.record], .7, ["a", "b"])
        self.assertEqual(len(misses), 1)
        self.assertEqual(misses[0]["category"], "below_threshold")
        self.assertAlmostEqual(misses[0]["matched_confidence"], .2)

    def test_budget_selection(self):
        out = summarize_model([self.record], ["a", "b"], [.1, .7, .99])
        self.assertEqual(out["best_f1_threshold"], .1)
        self.assertEqual(out["max_recall_under_fp_budget"]["0.5"], .99)


if __name__ == "__main__":
    unittest.main()
