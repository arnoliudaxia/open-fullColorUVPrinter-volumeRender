"""Opt-in end-to-end test for voxel SPP checkpoints."""
import json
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
    def render(self, output, spp, seed, *extra, expected_light):
        subprocess.run([
            sys.executable, "Render/render_voxel.py", "--gpus", "0",
            "--width", "12", "--height", "12", "--no-auto-meter",
            "--output-dir", str(output), "--spp", str(spp), "--seed", str(seed), *extra,
        ], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        for name in ("linear_rgb.exr", "rgb.png", "mono31_single_seed.npz", "spectral_rgb.npz"):
            self.assertTrue((output / name).is_file(), output / name)
        disabled = "--no-boundary" in extra
        direction = "forward" if disabled and expected_light == "area" else "backward"
        for name in ("metadata.json", "run_metadata.json"):
            path = output / name
            metadata = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["light"], expected_light, path)
            self.assertEqual(metadata["integrator"], direction, path)
            geometry = metadata.get("geometry", metadata)
            self.assertEqual(geometry["volume_boundary_ior"], None if disabled else 1.5)
            self.assertEqual(geometry["volume_boundary_shape"], None if disabled else "voxel")
            if name == "run_metadata.json":
                self.assertEqual(geometry["volume_boundary_bsdf"], "null" if disabled else "dielectric")
                self.assertEqual(metadata["max_depth"], 96)
        with np.load(output / "spectral_rgb.npz") as data:
            return data["linear_srgb"]

    def test_area_light_routing(self):
        # The shipped scene has a camera rectangle. Also force area lighting
        # on an environment-only scene so ignoring the override would fail.
        sample = ROOT / "examples/Part0OnWhiteNoBlack/part0_layout.json"
        scene = json.loads(sample.read_text(encoding="utf-8"))
        del scene["area_light"]
        scene["environment"]["scale"] = 1.0
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "environment.json"
            config.write_text(json.dumps(scene), encoding="utf-8")
            for case, flags in (
                ("automatic", ()),
                ("no_boundary", ("--no-boundary",)),
                ("override", ("--scene-config", str(config), "--light", "area")),
                ("override_no_boundary", ("--scene-config", str(config), "--light", "area", "--no-boundary")),
            ):
                with self.subTest(case=case):
                    rgb = self.render(Path(tmp) / case, 5, 61000, *flags, expected_light="area")
                    self.assertGreater(float(rgb.mean()), 0)

    def test_saved_frame_and_fitted_material_settings(self):
        from Render._voxel_renderer import image_size, material_settings
        from Render.scene_layout import scene_layout_from_dict

        source = ROOT / 'examples/Part0OnWhiteNoBlack/part0_layout.json'
        scene = json.loads(source.read_text(encoding='utf-8'))
        legacy = scene_layout_from_dict(scene)
        self.assertEqual(image_size(None, None, [legacy]), (512, 512))
        self.assertEqual(image_size(640, None, [legacy]), (640, 512))
        scene['camera']['aspect_ratio'] = '3:4'
        tall = scene_layout_from_dict(scene)
        self.assertEqual(image_size(None, None, [tall]), (384, 512))
        self.assertEqual(image_size(None, 800, [tall]), (600, 800))
        scene['camera']['aspect_ratio'] = '16:9'
        wide = scene_layout_from_dict(scene)
        self.assertEqual(image_size(1024, None, [wide]), (1024, 576))
        with self.assertRaisesRegex(ValueError, 'aspect ratios differ'):
            image_size(800, None, [tall, wide])
        self.assertEqual(image_size(256, 256, [wide]), (256, 256))

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = folder / 'scene.json'
            config.write_text(json.dumps(scene))
            settings = folder / 'settings.json'
            indices = [1.54 - .001 * i for i in range(31)]
            data = dict(wavelengths_nm=list(range(400, 701, 10)), n=indices, g=.72, layer_thickness_um=14)
            settings.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'layer_thickness_um'):
                material_settings(settings, 27)
            subprocess.run([
                sys.executable, 'Render/render_voxel.py', '--gpus', '0', '--scene-config', str(config),
                '--material-settings', str(settings), '--width', '32', '--spp', '2',
                '--material-reference-layer-um', '14', '--output-dir', str(folder),
            ], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            run = json.loads((folder / 'run_metadata.json').read_text())
            self.assertEqual(run['g'], .72)
            self.assertEqual([b['boundary_ior'] for b in run['bands']], indices)
            with np.load(folder / 'spectral_rgb.npz') as result:
                self.assertEqual(result['radiance'].shape, (18, 32, 31))

    def test_weighted_checkpoints(self):
        import mitsuba as mi  # Bitmap I/O requires no global variant selection.

        def render(output, spp, seed, *extra):
            return self.render(output, spp, seed, "--light", "environment", *extra,
                               expected_light="environment")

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
