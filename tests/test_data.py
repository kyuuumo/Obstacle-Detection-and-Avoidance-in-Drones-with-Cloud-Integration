from pathlib import Path
import tempfile
import unittest

from evaluate import check_data


class DatasetChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for group in ("train", "valid", "test"):
            path = self.root / group
            (path / "images").mkdir(parents=True)
            (path / "labels").mkdir()
            (path / "images/1.png").write_bytes(group.encode())
            (path / "labels/1.txt").write_text("0 0.4 0.5 0.1 0.1")
        self.label = self.root / "valid/labels/1.txt"

    def test_exact_leakage_fails(self):
        (self.root / "test/images/1.png").write_bytes(b"train")
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_data(self.root, "test")

    def test_missing_annotation_fails(self):
        self.label.unlink()
        with self.assertRaisesRegex(ValueError, "Missing label"):
            check_data(self.root, "valid")

    def test_unknown_class_fails(self):
        self.label.write_text("6 0.2 0.2 0.3 0.3")
        with self.assertRaisesRegex(ValueError, "Invalid label"):
            check_data(self.root, "valid")

    def test_empty_label_allowed(self):
        self.label.write_text("")
        self.assertEqual(len(check_data(self.root, "valid")), 2)
