"""Opt-in end-to-end test for voxel SPP checkpoints."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.getenv("RUN_FORWARD_CUDA_TESTS") == "1", "opt-in CUDA test")
class SppCheckpointCliTest(unittest.TestCase):
    def test_weighted_checkpoints(self):
        import mitsuba as mi  # Bitmap I/O requires no global variant selection.

        def render(output, spp, seed, *extra):
            subprocess.run([
                sys.executable, "Render/render_voxel.py", "--gpus", "0",
                "--width", "12", "--height", "12", "--integrator", "backward",
                "--hide-emitters", "--camera-light", "--no-auto-meter",
                "--output-dir", str(output), "--spp", str(spp), "--seed", str(seed), *extra,
            ], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            for name in ("linear_rgb.exr", "rgb.png", "mono31_single_seed.npz",
                         "spectral_rgb.npz", "metadata.json", "run_metadata.json"):
                self.assertTrue((output / name).is_file(), output / name)
            with np.load(output / "spectral_rgb.npz") as data:
                return data["linear_srgb"]

        def exr(directory):
            return np.array(mi.Bitmap(str(directory / "linear_rgb.exr")))

        with TemporaryDirectory() as tmp:
            output, first, second = (Path(tmp) / name for name in ("output", "first", "second"))
            total = render(output, 5, 61000, "--spp-checkpoints", "2", "5")
            a = render(first, 2, 61000)
            b = render(second, 3, 61001)

            checkpoint = output / "spp_002"
            self.assertEqual([p for p in output.iterdir() if p.is_dir()], [checkpoint])
            self.assertEqual(list(checkpoint.iterdir()), [checkpoint / "linear_rgb.exr"])
            for directory in (first, second):
                self.assertFalse(any(p.is_dir() for p in directory.iterdir()))

            tol = dict(rtol=1e-5, atol=1e-6, equal_nan=False)
            self.assertFalse(np.allclose(a, b, **tol))
            np.testing.assert_allclose(exr(checkpoint), exr(first), **tol)
            np.testing.assert_allclose(total, (2 * a + 3 * b) / 5, **tol)
            np.testing.assert_allclose(exr(output), total, **tol)


if __name__ == "__main__":
    unittest.main()
