"""Opt-in CUDA regressions for air/resin boundaries in packed voxel grids."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv("RUN_FORWARD_CUDA_TESTS") == "1", "opt-in CUDA test")
class VoxelBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mitsuba as mi

        if previous := mi.variant():
            cls.addClassCleanup(mi.set_variant, previous)
        mi.set_variant("cuda_ad_mono")

    def test_crossed_face_after_multi_voxel_jump(self):
        import drjit as dr
        import mitsuba as mi
        import numpy as np
        from Render._voxel_renderer import PackedMaterialGrid
        from Render.voxel_boundary import _face

        # The x=3/8 interface is the only material transition, even though
        # several X/Y/Z planes were crossed in each direction. Rotation takes
        # local +X to world +Y. Air has index 1, not 0.
        voxels = np.zeros((7, 8, 8), dtype=np.uint8)
        voxels[:, :, :3] = 1
        tr = mi.ScalarTransform4f().rotate([0, 0, 1], 90).scale([10, 2, 5])
        packed = voxels[:, :, ::2] | (voxels[:, :, 1::2] << 4)
        grid = PackedMaterialGrid(packed, voxels.shape, tr)
        t, normal = _face(
            grid, 1, mi.Point3f([.9, .1], [.5, .5], [.2, .6]),
            mi.Vector3f([-.8, .8], [.4, .2], [.1, -.4]), mi.Transform4f(tr),
            mi.Float(0), mi.Float(1), mi.Bool([True, False]), mi.Bool([True, True]),
        )
        self.assertTrue(dr.allclose(t, mi.Float([.65625, .34375])))
        self.assertTrue(dr.allclose(normal, mi.Normal3f(0, [1, -1], 0), atol=1e-6))

    def _reflectance(self, *slabs):
        import numpy as np
        from Render._voxel_renderer import D65_BAND_AVERAGES, parse_args, render_spectrum
        from Render.scene_layout import SceneLayout, save_scene_layout

        root = Path(self.enterContext(TemporaryDirectory()))
        sigma = {"clear": 0, "air": 0, "other": 0, "black": 3}
        indices = {name: i for i, name in enumerate(sigma)}  # Air is 1, not 0.
        (root / "map.json").write_text(json.dumps({"bits_per_index": 4, "material_to_index": indices}))
        for name, extinction in sigma.items():
            (root / f"{name}.csv").write_text(
                "wavelength_nm,sigma_t_per_layer,albedo\n"
                + "".join(f"{nm},{extinction},0\n" for nm in range(400, 701, 10))
            )

        # Off-camera columns set the Woodcock majorant to 3 per layer. The
        # probability of skipping a whole slab or air gap is at most exp(-18).
        layers = np.repeat([indices[name] for name in slabs], 6)
        grid = np.empty((len(layers), 24, 24), dtype=np.uint8)
        grid[:] = layers[:, None, None]
        grid[:, :, (0, -1)] = indices["black"]
        packed = grid[:, :, ::2] | (grid[:, :, 1::2] << 4)
        np.savez(root / "slabs.npz", bits_per_index=4, shape_zyx=grid.shape,
                 material_indices_packed=packed)

        # All pixels look nearly straight down the central columns. Only rays
        # returning to the camera side can see the rectangle.
        save_scene_layout(root / "scene.json", SceneLayout(
            volume_center=(0, 0, 0), volume_rotation_degrees_xyz=(0, 0, 0),
            camera_position=(0, 0, 4), camera_target=(0, 0, 0), camera_up=(0, 1, 0),
            camera_fov_degrees=2, environment_d65_scale=0,
            camera_light=True, area_light_size=(3, 3), area_light_d65_scale=1,
        ))
        argv = [
            "render_voxel", "--no-auto-meter", "--boundary-shape", "voxel", "--boundary-ior", "1.5",
            "--voxel-npz", str(root / "slabs.npz"), "--scene-config", str(root / "scene.json"),
            "--material-map", str(root / "map.json"), "--material-dir", str(root),
            "--xy-dpi", "254", "--layer-thickness-um", "100", "--max-depth", "12",
            "--width", "16", "--height", "16", "--spp", "256", "--seed", "61000",
        ]
        with patch("sys.argv", argv):
            args = parse_args()
        radiance, _ = render_spectrum(args, (15,))
        self.assertEqual(radiance.shape, (1, 16, 16, 1))
        return float(radiance.mean()) / D65_BAND_AVERAGES[15]

    def test_air_columns_inside_box_do_not_reflect(self):
        self.assertEqual(self._reflectance("air"), 0)

    def test_absorbing_solid_reflects_only_at_entry(self):
        self.assertAlmostEqual(self._reflectance("black"), 0.04, delta=0.005)

    def test_lossless_slab_interfaces(self):
        # Same resin thickness throughout. A material ID change adds no faces;
        # an air gap adds two. Sum all bounces between N lossless interfaces.
        r = 0.04
        for slabs, n in (
            (("clear", "clear"), 2),
            (("clear", "other"), 2),
            (("air", "clear", "air", "clear", "air"), 4),
        ):
            with self.subTest(slabs=slabs):
                expected = n * r / (1 + (n - 1) * r)
                self.assertAlmostEqual(self._reflectance(*slabs), expected, delta=0.008)
