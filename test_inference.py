import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from evaluate import class_names, scores, sha256
from inference import annotate


class InferenceTests(unittest.TestCase):
    def test_original_frame_is_passed_to_model(self):
        frame = object()
        model = Mock()
        result = Mock()
        model.predict.return_value = [result]

        self.assertIs(annotate(model, frame, 0.6), result.plot.return_value)
        model.predict.assert_called_once_with(frame, imgsz=640, conf=0.6,
                                              verbose=False)
        result.plot.assert_called_once_with()

    def test_validation_metrics(self):
        metrics = Mock()
        metrics.box.mp = 0.8
        metrics.box.mr = 0.7
        metrics.box.map50 = 0.75
        metrics.box.map = 0.5
        self.assertEqual(scores(metrics), {
            "precision": 0.8, "recall": 0.7, "map50": 0.75, "map50_95": 0.5
        })

    def test_dataset_class_order(self):
        self.assertEqual(class_names(["bird", "kite"]), {0: "bird", 1: "kite"})
        self.assertEqual(class_names({"0": "kite", "1": "bird"}), {0: "kite", 1: "bird"})

    def test_checkpoint_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.pt"
            path.write_bytes(b"abc")
            self.assertEqual(sha256(path),
                             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


if __name__ == "__main__":
    unittest.main()
