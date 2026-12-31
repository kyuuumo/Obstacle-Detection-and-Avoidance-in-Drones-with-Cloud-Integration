import unittest

import numpy as np

from resolution_analysis import summarize_records, timing_summary
from threshold_analysis import match_predictions


class ResolutionTests(unittest.TestCase):
    def test_stratified_counts_and_false_positives(self):
        gt = np.array([[0, 1, 1, 21, 21], [1, 1, 1, 100, 100]], dtype=float)
        pred = np.array([[0, .8, 1, 1, 21, 21],
                         [1, .2, 1, 1, 100, 100],
                         [0, .6, 200, 200, 220, 220]], dtype=np.float32)
        record = {"image": "example.jpg", "gt": gt, "pred": pred,
                  "matched": match_predictions(gt, pred)}
        s = summarize_records([record], "example.pt", thresholds=[.2, .7])
        r = s["selected_thresholds"]["0.7"]
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 0, 1))
        self.assertEqual(r["by_size"]["small"]["recall"], 1)
        self.assertEqual(r["by_size"]["large"]["recall"], 0)
        self.assertEqual(s["sweep"][0]["fp"], 1)
        self.assertIsNone(r["by_size"]["medium"]["recall"])

    def test_timing_excludes_first_and_partial_batch(self):
        rows = [{"preprocess": 1, "inference": i, "postprocess": 2} for i in [100, 100, 4, 4, 99]]
        timing = timing_summary(rows, batch=2)
        self.assertEqual(timing["images"], 2)
        self.assertEqual(timing["mean_inference_ms"], 4)
        self.assertEqual(timing["mean_total_ms"], 7)
        self.assertEqual(timing["excluded_tail_images"], 1)


if __name__ == "__main__":
    unittest.main()
