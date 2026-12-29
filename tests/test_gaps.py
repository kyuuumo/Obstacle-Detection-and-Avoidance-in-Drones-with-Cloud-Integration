import unittest
from gaps import error, masks, results


class GapDesign(unittest.TestCase):
    def test_equal_observation_rates_and_balanced_times(self):
        for kind in ("burst", "isolated"):
            counts = [0] * 20
            for phase in range(5):
                times = sorted(masks(phase)[kind])
                self.assertEqual(len(times), 4)
                self.assertEqual([b - a for a, b in zip(times, times[1:])],
                                 [1 if kind == "burst" else 5] * 3)
                for t in times:
                    counts[t] += 1
            self.assertEqual(counts, [1] * 20)

    def test_perfect_linear_extrapolation_without_noise(self):
        truth = {t: t for t in range(-2, 20)}
        for mask in masks(0).values():
            visible = {i: truth[i] for i in truth if i not in mask}
            self.assertEqual(error(truth, visible, mask, "velocity"), 0)

    def test_known_hold_error(self):
        truth = {t: t for t in range(-2, 20)}
        self.assertEqual(error(truth, truth, masks(1)["isolated"], "hold"), 1)
        self.assertAlmostEqual(error(truth, truth, masks(1)["burst"], "hold"), 7.5**.5)

    def test_repeatable(self):
        self.assertEqual(list(results(1, 3)), list(results(1, 3)))
        self.assertNotEqual(list(results(2, 3)), list(results(1, 3)))
