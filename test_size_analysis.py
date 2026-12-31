import unittest

import numpy as np

from size_analysis import box_key, matched_misses, size_bin, summarize_size


class SizeTests(unittest.TestCase):
    def test_area_boundaries(self):
        self.assertEqual(size_bin(1023.99), "small")
        self.assertEqual(size_bin(1024), "medium")
        self.assertEqual(size_bin(9215.99), "medium")
        self.assertEqual(size_bin(9216), "large")

    def test_match_rounded_coords_and_identical_duplicates(self):
        key = box_key("a.jpg", "kite", [1.234, 2, 20, 20])
        obj = (0, "kite", "small")
        observations = {key: [obj, obj]}
        miss = {"image": "a.jpg", "class": "kite", "box": [1.23, 2, 20, 20],
                "category": "below_threshold"}
        self.assertEqual(matched_misses([miss, miss], observations), [(obj, "below_threshold")] * 2)
        with self.assertRaises(ValueError):
            matched_misses([miss] * 3, observations)

    def test_empty_size_stratum(self):
        gt = np.array([[1, 0, 3], [0, 0, 2]])
        fn = np.array([[1, 0, 0], [0, 0, 1]])
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        rows = summarize_size(gt, fn, weights)
        self.assertEqual(rows[0]["recall"], 0)
        self.assertIsNone(rows[1]["recall"])
        self.assertEqual(rows[2]["recall"], .8)
        self.assertEqual(rows[0]["images_with_gt"], 1)


if __name__ == "__main__":
    unittest.main()
