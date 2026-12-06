"""GPU selection and wavelength assembly tests that do not require CUDA."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from Render.render_voxel import assign_bands, device_tokens, merge_bands, select_devices


class GpuDispatchTest(unittest.TestCase):
    def test_device_selection(self):
        self.assertEqual(device_tokens((0,), None), ('0',))
        self.assertEqual(device_tokens((2, 0, 1), '4,6,GPU-abc'), ('GPU-abc', '4', '6'))
        self.assertEqual(device_tokens((2, 0, 3, 1), None), ('2', '0', '3', '1'))
        for gpus, visible in [
            ((), None), ((-1,), None), ((0, 0), None),
            ((1,), '3'), ((0, 1), '3,3'), ((1,), '3,-1,6'),
        ]:
            with self.subTest(gpus=gpus, visible=visible), self.assertRaises(ValueError):
                device_tokens(gpus, visible)

    def test_automatic_selection_uses_visible_devices(self):
        for count in (1, 2, 4, 8):
            self.assertEqual(select_devices(None, None, count, 31), tuple(map(str, range(count))))
        self.assertEqual(select_devices(None, '3,7', 2, 31), ('3', '7'))
        self.assertEqual(len(select_devices(None, None, 32, 31)), 31)
        with self.assertRaises(ValueError):
            select_devices(None, '', 0, 31)
        with self.assertRaises(ValueError):
            select_devices([0, 1, 2, 3, 4], None, 8, 31)

    def test_assign_and_merge_all_supported_gpu_counts(self):
        for count, sizes in [(1, [31]), (2, [16, 15]), (3, [11, 10, 10]), (4, [8, 8, 8, 7])]:
            with self.subTest(count=count), TemporaryDirectory() as tmp:
                assignments = assign_bands(31, count)
                self.assertEqual(list(map(len, assignments)), sizes)
                parts = []
                for worker, bands in enumerate(assignments):
                    path = Path(tmp) / f'{worker}.npy'
                    np.save(path, np.asarray(bands, dtype=np.float32)[None, None, None, :])
                    parts.append((path, {'bands': [{'band_index': i} for i in bands]}))
                merged, records = merge_bands(parts[::-1], 31)
                np.testing.assert_array_equal(merged[0, 0, 0], np.arange(31))
                self.assertEqual([record['band_index'] for record in records], list(range(31)))
