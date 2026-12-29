import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from game import colour_detector, evade, tick
from screen import Marker
from vision import Detection, detect, draw, frames, infer, load_model


class Stub:
    def __init__(self, empty=False):
        self.empty = empty

    def predict(self, frame, **kwargs):
        self.input = frame
        self.settings = kwargs
        boxes = SimpleNamespace(xyxy=np.array([[5, 6, 25, 30], [80, 60, 110, 75]]),
                                cls=np.array([4, 4]), conf=np.array([.91, .73]))
        return [SimpleNamespace(names={4: "kite"}, boxes=None if self.empty else boxes)]


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 120, 3), dtype=np.uint8)
        self.model = Stub()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def test_same_class_different_scores(self):
        dets = detect(self.model, self.image, .7)
        self.assertEqual([(b.name, b.confidence) for b in dets], [("kite", .91), ("kite", .73)])
        self.assertEqual(self.model.settings["conf"], .7)

    def test_native_coordinates(self):
        dets = detect(self.model, self.image, .7)
        self.assertIs(self.model.input, self.image)
        view = draw(self.image, dets)
        self.assertTrue(view[75, 110].any())
        self.assertFalse(self.image.any())

    def test_missing_frames_retained(self):
        self.assertEqual(infer([self.image] * 4, Stub(True), self.tmp, limit=2), 2)
        with (self.tmp / "predictions.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([x["frame"] for x in rows], ["0", "1"])
        self.assertTrue(all(x["label"] == "" for x in rows))

    def test_video_encoder_uses_composite_width(self):
        infer([self.image] * 3, self.model, self.tmp, record=True, side_by_side=True)
        video = list(frames(str(self.tmp / "preview.avi")))
        self.assertEqual([im.shape for im in video], [(80, 240, 3)] * 3)

    def test_no_overwrite(self):
        infer([self.image], self.model, self.tmp)
        with self.assertRaises(FileExistsError):
            infer([self.image], self.model, self.tmp)

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            load_model(self.tmp / "absent.pt")

    def test_rendered_obstacle_reaches_detector(self):
        pos, image, n = tick(55, (320, 250), colour_detector)
        self.assertEqual(n, 1)
        self.assertGreater(pos[0], 320)
        self.assertEqual(image.shape, (480, 640, 3))

    def test_no_detections_keep_position(self):
        self.assertEqual(evade((10, 10), [], 20, 20), (10, 10))

    def test_marker_stays_in_frame(self):
        box = Detection("bird", 1., (8, 8, 10, 10))
        self.assertEqual(evade((9, 9), [box], 10, 10), (9, 9))

    def test_marker_uses_source_dimensions(self):
        marker = Marker()
        marker(self.image, [])
        self.assertEqual(marker.pos, (60, 40))
        marker(self.image[:40], [])
        self.assertEqual(marker.pos, (60, 20))

    def test_image_read(self):
        cv2.imwrite(str(self.tmp / "img.png"), self.image)
        frame, = frames(str(self.tmp))
        np.testing.assert_array_equal(frame, self.image)
