"""Opt-in CUDA regressions for dielectric boundaries and camera-visible light."""
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv("RUN_FORWARD_CUDA_TESTS") == "1", "opt-in CUDA test")
class DielectricTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mitsuba as mi

        if previous := mi.variant():
            cls.addClassCleanup(mi.set_variant, previous)
        mi.set_variant("cuda_ad_mono")

    def test_fresnel_snell_and_tir(self):
        import drjit as dr
        import mitsuba as mi
        from Render.dielectric import interface

        n = mi.Normal3f(0, 1, 0)
        d = mi.Vector3f(0, -1, 0)
        f, r, t = interface(d, n, 1.5)
        self.assertTrue(dr.allclose(f, 0.04))
        self.assertTrue(dr.allclose(r, -d))
        self.assertTrue(dr.allclose(t, d))

        # 60 degrees: sin(theta_t) = sin(60) / 1.5; reverse IOR gives TIR.
        s = math.sqrt(3) / 2
        d = mi.Vector3f(s, -0.5, 0)
        f, r, t = interface(d, n, 1.5)
        self.assertTrue(dr.allclose(f, 0.0891867, atol=1e-6))
        self.assertTrue(dr.allclose(r, mi.Vector3f(s, 0.5, 0)))
        self.assertTrue(dr.allclose(t, mi.Vector3f(s / 1.5, -math.sqrt(2 / 3), 0)))
        f, r, _ = interface(d, n, 1 / 1.5)
        self.assertTrue(dr.allclose(f, 1.0))
        self.assertTrue(dr.allclose(r, mi.Vector3f(s, 0.5, 0)))

    def test_cylinder_rim_and_normals(self):
        import drjit as dr
        import mitsuba as mi
        from Render.dielectric import _surface

        transform = mi.Transform4f(mi.ScalarTransform4f().scale([2, 1, 3]))
        # A ray parallel to Z at a box corner misses the circular cap.
        _, _, hit = _surface(mi.Point3f(.03, .03, 2), mi.Vector3f(0, 0, -1), transform, True, True)
        self.assertFalse(bool(hit[0]))
        # At local (0.8,0.9), the world normal is proportional to (0.3/2, 0.4, 0).
        t, n, hit = _surface(mi.Point3f(.8, .5, .5), mi.Vector3f(0, 1, 0), transform, True, False)
        self.assertTrue(bool(hit[0]))
        self.assertAlmostEqual(float(t[0]), .4, places=5)
        self.assertTrue(dr.allclose(n, dr.normalize(mi.Normal3f(.15, .4, 0))))

    def test_shell_rejects_internal_air_but_ignores_padding(self):
        import numpy as np
        from Render.dielectric import validate_shell

        # Odd width: the high nibble of the final byte is not an air voxel.
        packed = np.full((2, 9, 5), 0x11, dtype=np.uint8)
        packed[:, :, -1] = 1
        validate_shell(packed, (2, 9, 9), 0, 'box')
        packed[1, 4, 2] = 0x10
        for kind in ('box', 'cylinder'):
            with self.assertRaises(ValueError):
                validate_shell(packed, (2, 9, 9), 0, kind)

    def _cube(self, sigma, *, ior=1.5, shape="box", area=False):
        import numpy as np
        from Render._voxel_renderer import D65_BAND_AVERAGES, parse_args, render_spectrum
        from Render.scene_layout import SceneLayout, save_scene_layout

        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "map.json").write_text('{"bits_per_index":4,"material_to_index":{"bulk":0,"air":1}}')
        (root / "air.csv").write_text(
            "wavelength_nm,sigma_t_per_layer,albedo\n"
            + "".join(f"{nm},0,0\n" for nm in range(400, 701, 10))
        )
        (root / "bulk.csv").write_text(
            "wavelength_nm,sigma_t_per_layer,albedo\n"
            + "".join(f"{nm},{sigma},0\n" for nm in range(400, 701, 10))
        )
        packed = np.zeros((4, 4, 2), dtype=np.uint8)
        if shape == "cylinder":  # The four corner columns are outside the disk.
            packed[:, (0, -1), :] = (1, 16)
        np.savez(root / "cube.npz", bits_per_index=4, shape_zyx=(4, 4, 4),
                 material_indices_packed=packed)
        save_scene_layout(root / "scene.json", SceneLayout(
            volume_center=(0, 0, 0), volume_rotation_degrees_xyz=(0, 0, 0),
            camera_position=(0, 0, 20), camera_target=(0, 0, 0), camera_up=(0, 1, 0),
            camera_fov_degrees=4, environment_d65_scale=0 if area else 2,
            camera_light=area, area_light_size=(3, 3), area_light_d65_scale=2 if area else 0,
        ))
        argv = [
            "render_voxel", "--no-auto-meter", "--boundary-ior", str(ior), "--boundary-shape", shape,
            "--voxel-npz", str(root / "cube.npz"), "--scene-config", str(root / "scene.json"),
            "--material-map", str(root / "map.json"), "--material-dir", str(root),
            "--xy-dpi", "254", "--layer-thickness-um", "100", "--max-depth", "12",
            "--width", "32", "--height", "32", "--spp", "512", "--seed", "61000",
        ]
        with patch("sys.argv", argv):
            args = parse_args()
        radiance, _ = render_spectrum(args, (15,))
        self.assertEqual(radiance.shape, (1, 32, 32, 1))
        image = radiance[0, :, :, 0]
        self.assertFalse(image[:2].any())  # Even the nearest face misses these rows.
        return float(image[9:-9, 9:-9].mean()) / (2 * D65_BAND_AVERAGES[15])

    def test_absorber_leaves_only_surface_reflection(self):
        # Optical depth 40. The direct reflection is evaluated deterministically.
        self.assertAlmostEqual(self._cube(10, ior=1.0), 0, delta=1e-5)
        for area in (False, True):
            with self.subTest(area=area):
                self.assertAlmostEqual(self._cube(10, area=area), 0.04, delta=0.0035)

    def test_lossless_uniform_environment(self):
        for ior, shape in ((1.0, "box"), (1.5, "box"), (1.5, "cylinder")):
            with self.subTest(ior=ior, shape=shape):
                self.assertAlmostEqual(self._cube(0, ior=ior, shape=shape), 1, delta=0.02)

    def test_lossless_camera_light_includes_internal_reflections(self):
        # Only paths returning to the camera side see the large rectangle.
        # R + (1-R)² R / (1-R²) sums all such paths between the parallel faces.
        self.assertAlmostEqual(self._cube(0, area=True), 2 * 0.04 / 1.04, delta=0.005)
