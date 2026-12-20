"""Stable62 layer limits, reference views and optional CPU/CUDA parity."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from Render.vox4.optics import Stable62, km
from Render.vox4.render_voxel import main, parse_args, render_axis


class Stable62Test(unittest.TestCase):
    def test_layer_limits(self):
        # Identity, pure absorption (Beer-Lambert), and pure scattering.
        r, t = km(np.array([0., 2., 0.]), np.array([0., 0., 4.]), 0.25)
        np.testing.assert_allclose(r, [0, 0, 0.5])
        np.testing.assert_allclose(t, [1, np.exp(-0.5), 0.5])

    def test_reversing_stack_swaps_reflectances(self):
        engine = Stable62("cpu")
        layer = engine.layer(0.014)
        rays = np.array([[0, 4], [5, 6], [4, 0]], dtype=np.uint8)
        front, back, trans = engine.transport(rays, layer)
        self.assertFalse(np.allclose(front, back))
        np.testing.assert_allclose(front, back[::-1])
        np.testing.assert_allclose(trans[0], trans[1])

    def test_material_footprint_distinguishes_air_from_transparent_ink(self):
        engine = Stable62("cpu")
        args = parse_args(["--footprint", "material", "--pixel-mm", "1"])
        labels = np.array([[[6, 5]]], dtype=np.uint8)
        views = {bg: im for _, bg, _, im in render_axis(labels, (1, 1, 1), 0, [1], engine, args)}
        np.testing.assert_array_equal(views["black"], np.zeros((1, 2, 3)))
        white = engine.band_to_camera.sum(axis=0)
        np.testing.assert_allclose(views["white"][0, 0], white)
        np.testing.assert_allclose(views["white"][0, 1], white * (1 - engine.pack["normal_external_reflection"]))

    def test_six_native_views(self):
        # White-camera top-left pixels from VoxSlice_4_0 f37e108 render_case
        # (CPU, pitch row/col/slice = 0.127, 25.4/300, 0.05 mm, production rotations).
        expected = [
            [0.36469010, 0.99578965, 0.64700264], [0.09058829, 0.22384143, 0.11724419],
            [0.05695622, 0.14287239, 0.04224697], [0.06140739, 0.21322922, 0.13149151],
            [0.05189108, 0.08714262, 0.02104612], [0.04339655, 0.08494706, 0.01971324],
        ]
        root = Path(self.enterContext(TemporaryDirectory()))
        labels = (np.arange(60).reshape(3, 4, 5) % 7).astype(np.uint8)
        labels[:, 0, 0] = 6
        labels[:, 0, 1] = 5
        # Simulate a reversed PNG conversion with odd X and zero padding.
        packed = labels[::-1, :, ::2].copy()
        packed[:, :, :-1] |= labels[::-1, :, 1::2] << 4
        np.savez(root / "voxels.npz", material_indices_packed=packed, shape_zyx=labels.shape, bits_per_index=4)
        mapping = {name: i for i, name in enumerate("CMYKWEA")}
        (root / "map.json").write_text(json.dumps({"bits_per_index": 4, "material_to_index": mapping}))
        out = root / "render"
        main(["--device", "cpu", "--ray-batch", "3", "--reverse-z", "--y-dpi", "200",
              "--layer-thickness-um", "50", "--voxel-npz", str(root / "voxels.npz"),
              "--material-map", str(root / "map.json"), "--output-dir", str(out)])
        record = json.loads((out / "result.json").read_text())
        self.assertEqual(len(list(out.glob("v*.png"))), 24)
        self.assertEqual(len(list(out.glob("v*.f32"))), 24)
        self.assertTrue((out / "contact_sheet.png").exists())
        for i, pixel in enumerate(expected):
            entry = record["views"][str(i + 1)]["backgrounds"]["white"]["camera"]
            height, width = [(5, 4), (4, 2), (5, 2)][i // 2]
            self.assertEqual(entry["shape"], [height, width, 3])
            linear = np.fromfile(out / entry["linear"], dtype="<f4").reshape(entry["shape"])
            np.testing.assert_allclose(linear[0, 0], pixel, atol=1e-7)
            with Image.open(out / entry["image"]) as png:
                self.assertEqual(png.size, (width, height))
                np.testing.assert_array_equal(np.asarray(png), Stable62("cpu").encode(linear))

    @unittest.skipUnless(os.getenv("RUN_VOX4_CUDA_TESTS") == "1", "opt-in CuPy test")
    def test_cuda_matches_cpu(self):
        rays = np.random.default_rng(42).integers(7, size=(73, 257), dtype=np.uint8)
        cpu, gpu = Stable62("cpu"), Stable62("cuda")
        np.testing.assert_allclose(gpu.transport(rays, gpu.layer(0.014)),
                                   cpu.transport(rays, cpu.layer(0.014)), rtol=1e-12, atol=1e-14)
