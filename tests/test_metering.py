"""CPU-only tests for single-view light metering."""

import json
import unittest

import numpy as np

from Render.metering import meter_light


class MeterLightTest(unittest.TestCase):
    def test_only_positive_y_contributes_to_both_statistics(self):
        xyz = np.ones((2, 3, 3), dtype=np.float32)
        xyz[..., 1] = [[0, -1, 0.04], [0.09, 0.14, 0]]
        rgb = np.where(xyz > 0, 0.2, 100.0)
        xyz.setflags(write=False)
        rgb.setflags(write=False)
        result = meter_light(xyz, rgb)
        self.assertAlmostEqual(result["measured_median_y"], 0.09)
        self.assertAlmostEqual(result["gain"], 2.0, places=6)
        self.assertEqual(result["limited_by"], "median_y")
        json.dumps(result, allow_nan=False)

    def test_p99_of_per_pixel_maxima_not_global_max(self):
        xyz = np.full((1, 101, 3), 0.03)
        rgb = np.zeros_like(xyz)
        rgb[0, np.arange(101), np.arange(101) % 3] = np.arange(101) / 100
        rgb[0, -1, 1] = 100.0
        result = meter_light(xyz, rgb)
        self.assertAlmostEqual(result["p99"], 0.99)
        self.assertAlmostEqual(result["gain"], 0.98 / 0.99)
        self.assertEqual(result["limited_by"], "p99")

    def test_black_and_empty(self):
        for shape in [(2, 3, 3), (0, 2, 3)]:
            black = np.zeros(shape)
            result = meter_light(black, black)
            self.assertEqual(result["gain"], 1.0)
            json.dumps(result, allow_nan=False)

    def test_gain_bounds_and_extreme_values(self):
        for value, gain, reason in [
            (np.nextafter(0.0, 1.0), 16.0, "max_gain"),
            (np.finfo(float).max, 1.0 / 16.0, "min_gain"),
        ]:
            image = np.full((1, 2, 3), value)
            result = meter_light(image, image)
            self.assertEqual(result["gain"], gain)
            self.assertEqual(result["limited_by"], reason)
            json.dumps(result, allow_nan=False)

    def test_interpolation_across_extreme_rgb_values(self):
        xyz = np.full((1, 2, 3), 0.09)
        rgb = np.full_like(xyz, np.finfo(float).max)
        rgb[0, 0] *= -1
        result = meter_light(xyz, rgb)
        self.assertEqual(result["gain"], 1.0 / 16.0)
        json.dumps(result, allow_nan=False)

    def test_invalid_samples_and_nonpositive_peaks(self):
        xyz = np.full((1, 4, 3), 0.09)
        xyz[0, :2, 1] = [np.nan, np.inf]
        rgb = np.full_like(xyz, 10)
        rgb[0, 2:] = [[np.nan, 1, 1], [-1, 0, -2]]
        result = meter_light(xyz, rgb)
        self.assertAlmostEqual(result["gain"], 2.0)
        self.assertEqual(result["p99"], 0.0)
        json.dumps(result, allow_nan=False)
        rgb.fill(np.inf)
        result = meter_light(xyz, rgb)
        self.assertAlmostEqual(result["gain"], 2.0)
        json.dumps(result, allow_nan=False)

    def test_invalid_shapes(self):
        image = np.zeros((2, 3, 3))
        for invalid in [image[0], image[..., :2]]:
            with self.assertRaises(ValueError):
                meter_light(invalid, invalid)
        with self.assertRaises(ValueError):
            meter_light(image, image[:1])


if __name__ == "__main__":
    unittest.main()
