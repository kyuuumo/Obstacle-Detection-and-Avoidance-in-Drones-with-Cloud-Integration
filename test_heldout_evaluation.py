import unittest
import numpy as np
from heldout_evaluation import recall_interval, summarize_fixed, paired_size_intervals
from threshold_analysis import match_predictions


def record(gt,pred,name="example.jpg"):
    gt=np.array(gt,dtype=float).reshape(-1,5)
    pred=np.array(pred,dtype=np.float32).reshape(-1,6)
    return {"image":name,"gt":gt,"pred":pred,"matched":match_predictions(gt,pred)}


class HeldoutTests(unittest.TestCase):
    def test_empty_strata(self):
        w=np.array([[1]])
        r=recall_interval(np.array([0]),np.array([0]),w)
        self.assertIsNone(r["recall"])
        self.assertIsNone(r["recall_ci95"])

    def test_fixed_cutoff_reconciles(self):
        names=["airplane","balloon","bird","helicopter","kite"]
        a=record([[0,0,0,20,20],[1,30,30,150,150]],
                 [[0,.8,0,0,20,20],[1,.2,30,30,150,150],[0,.6,50,50,70,70]])
        r=summarize_fixed([a],.5,names,np.array([[1],[1]]))
        self.assertEqual((r["overall"]["tp"],r["overall"]["fp"],r["overall"]["fn"]),(1,1,1))
        self.assertEqual(r["by_size"]["small"]["recall"],1)
        self.assertIsNone(r["by_size"]["medium"]["recall"])
        self.assertIsNone(r["by_class"]["bird"]["recall"])

    def test_paired_size_change(self):
        a={"per_image":[{"image":"a","size_gt":[1,0,1],"size_tp":[0,0,1]}]}
        b={"per_image":[{"image":"a","size_gt":[1,0,1],"size_tp":[1,0,0]}]}
        r=paired_size_intervals(a,b,np.array([[1],[1]]))
        self.assertEqual(r["small"]["delta_recall"],1)
        self.assertEqual(r["large"]["delta_recall"],-1)
        self.assertIsNone(r["medium"]["delta_recall"])


if __name__=="__main__":
    unittest.main()
