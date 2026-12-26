"""Regression tests with synthetic reference panels; no user data or GPU required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import calibrate as cal


class CalibrationTest(unittest.TestCase):
    def test_per_band_affine_map(self):
        low = np.array([0.25, 0.35])
        high = np.array([0.85, 0.90])
        ref_low = np.array([0.3, 0.3])
        ref_high = np.array([0.9, 0.9])
        g, b = cal.coefficients(low, high, ref_low, ref_high)
        np.testing.assert_allclose(g * low + b, ref_low)
        np.testing.assert_allclose(g * high + b, ref_high)
        np.testing.assert_allclose(g * (low + high) / 2 + b, 0.6)
        with self.assertRaises(ValueError):
            cal.coefficients(low, low, ref_low, ref_high)

    def test_holdout_and_extrapolation(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for filename, value in ((cal.LOW, 0.30), (cal.HIGH, 0.90)):
                cal.write(folder / filename, ["wavelength_nm", "reflectance"],
                          [(wl, value) for wl in reversed(cal.WL)])
            # The true map is R = M - 0.05. Changing the holdout must not
            # change the coefficients. Appended samples use the same map.
            rows = [("高反", 95), (cal.CHECK, 93), ("低反", 35), ("样品", 55), ("暗样品", 2)]
            source = folder / cal.DATA.name
            cal.write(source, ["name", *cal.BANDS], [[name, *([v] * len(cal.WL))] for name, v in rows])
            original = source.read_bytes()
            output = folder / "result"
            cal.calibrate(folder, output)
            self.assertEqual(original, source.read_bytes())
            values = {r["name"]: r for r in cal.read(output / "calibrated.csv")}
            self.assertAlmostEqual(float(values[cal.CHECK]["400nm"]), 88)
            self.assertAlmostEqual(float(values["样品"]["700nm"]), 50)
            self.assertAlmostEqual(float(values["暗样品"]["420nm"]), -3)
            self.assertEqual(values["暗样品"]["L"], "")
            self.assertEqual(len(cal.read(output / "extrapolation.csv")), len(cal.WL))
            with self.assertRaises(FileExistsError):
                cal.calibrate(folder, output)

    def test_no_silent_missing_bands_or_duplicate_anchors(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            cal.write(folder / cal.HIGH, ["wavelength_nm", "reflectance"], [[400, 0.9]])
            with self.assertRaisesRegex(ValueError, "missing reference"):
                cal.reference(folder / cal.HIGH)
            cal.write(folder / cal.DATA.name, ["name"], [["高反"], ["高反"], ["低反"], [cal.CHECK]])
            with self.assertRaisesRegex(ValueError, "高反"):
                cal.calibrate(folder, folder / "result")
