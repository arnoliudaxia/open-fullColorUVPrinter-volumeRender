"""Progressive sample counts and linear RGB reductions without CUDA."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from Render.checkpoints import (
    checkpoint_path, intermediate_spp, merge_checkpoint, render_progressive,
)


class CheckpointTest(unittest.TestCase):
    def test_intermediate_levels(self):
        self.assertIsNone(intermediate_spp(None, 10))
        self.assertIsNone(intermediate_spp([10], 10))
        self.assertEqual(intermediate_spp([7, 10, 2, 7], 10), [2, 7])
        for bad in (-1, 0, 11):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                intermediate_spp([2, bad], 10)

    def test_uneven_batches_accumulate_only_new_samples(self):
        args = Namespace(spp=10, spp_checkpoints=[2, 7], seed=43)
        calls, outputs = [], {}

        def render(part):
            calls.append((part.spp, part.seed))
            image = np.full((1, 1, 1, 1), len(calls), dtype=np.float32)
            return image, [{"render_seconds": 0.5}]

        weights = np.array([[1., -2., 0.5]])
        result, records = render_progressive(args, render, weights, outputs.__setitem__)
        self.assertEqual(calls, [(2, 43), (5, 44), (3, 45)])
        self.assertEqual((args.spp, args.seed), (10, 43))
        self.assertEqual(list(outputs), [2, 7])
        np.testing.assert_allclose(outputs[2].ravel(), weights[0])
        np.testing.assert_allclose(outputs[7].ravel(), weights[0] * (2 + 5 * 2) / 7)
        np.testing.assert_allclose(result, (2 + 5 * 2 + 3 * 3) / 10)
        self.assertEqual(records[0]["render_seconds"], 1.5)

    def test_worker_rgb_is_summed_per_view_with_final_gain(self):
        with TemporaryDirectory() as tmp:
            files = [Path(tmp) / f"worker_{i}.npy" for i in range(2)]
            for path, value in zip(files, ([2, -1, 1], [-3, 2, 4]), strict=True):
                rgb = np.zeros((2, 1, 1, 3), np.float32)
                rgb[1] = value
                np.save(checkpoint_path(path, 7), rgb)
            merged = merge_checkpoint(files, 7, 1, (1, 1, 3), 0.5)
            self.assertEqual(merged.dtype, np.float32)
            np.testing.assert_array_equal(merged[0, 0], [-0.5, 0.5, 2.5])
