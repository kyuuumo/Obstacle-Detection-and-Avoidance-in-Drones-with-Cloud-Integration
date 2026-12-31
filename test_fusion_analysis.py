import unittest
import numpy as np

from fusion_analysis import fuse_predictions, compare_paired
from threshold_analysis import match_predictions


def record(gt, pred, name="a.jpg"):
    gt = np.array(gt, dtype=float).reshape(-1, 5)
    pred = np.array(pred, dtype=np.float32).reshape(-1, 6)
    return {"image": name, "gt": gt, "pred": pred, "matched": match_predictions(gt, pred)}


class FusionTests(unittest.TestCase):
    def test_suppresses_cross_scale_only_same_class(self):
        base = [[0,.8,0,0,20,20], [0,.7,0,0,20,20]]
        high = [[0,.6,0,0,20,20], [1,.9,0,0,20,20], [0,.5,40,40,60,60]]
        out, stats = fuse_predictions(base, high)
        self.assertEqual(len(out), 4)
        self.assertEqual(stats["cross_scale_suppressed"], 1)
        self.assertEqual(sum(out[:,0] == 1), 1)

    def test_gate_independent_of_ground_truth_and_cap(self):
        base = [[0,.5,0,0,100,100]]
        high = [[1,.9,0,0,100,100], [2,.8,100,100,120,120]]
        out, stats = fuse_predictions(base, high, max_high_area=32**2, max_det=1)
        self.assertEqual(stats["high_gated_out"], 1)
        self.assertEqual(stats["cap_removed"], 1)
        self.assertEqual(out[0,0], 2)

    def test_tied_confidence_prefers_base(self):
        base = [[0,.5,0,0,20,20]]
        high = [[0,.5,1,1,21,21]]
        out, stats = fuse_predictions(base, high)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0,2], 0)
        self.assertEqual(stats["cross_scale_suppressed"], 1)

    def test_paired_recoveries_and_losses(self):
        gt = [[0,0,0,20,20],[1,30,30,150,150]]
        base = record(gt,[[0,.8,0,0,20,20]])
        new = record(gt,[[1,.9,30,30,150,150]])
        out = compare_paired([base],[new],.5,.5,resamples=5)
        self.assertEqual((out["gained"],out["lost"]),(1,1))
        self.assertEqual(out["by_size"]["small"]["lost"],1)
        self.assertEqual(out["by_size"]["large"]["gained"],1)
        self.assertEqual(out["delta_recall"],0)


if __name__ == "__main__":
    unittest.main()
