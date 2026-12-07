import unittest
from helpers import ROOT
from diffmacco2.utils.temperature import scheduled_tau


class TemperatureTests(unittest.TestCase):
    def test_schedule(self):
        for progress, expected in ((0, 1), (0.25, 0.55), (0.5, 0.1), (1, 0.1)):
            self.assertAlmostEqual(scheduled_tau(progress), expected)

    def test_invalid(self):
        for progress in (-1, 2, float("nan")):
            with self.assertRaises(ValueError):
                scheduled_tau(progress)
