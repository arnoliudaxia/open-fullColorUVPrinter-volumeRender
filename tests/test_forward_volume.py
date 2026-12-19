"""Opt-in CUDA checks for both custom volume path estimators."""
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv("RUN_FORWARD_CUDA_TESTS") == "1", "opt-in CUDA test")
class VolumePathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mitsuba as mi

        # The mesh tests select a different global variant at import time.
        if previous := mi.variant():
            cls.addClassCleanup(mi.set_variant, previous)
        mi.set_variant("cuda_ad_mono")

    def render_cube(self, albedo, spp, *, rectangle=False, integrator="forward",
                    depth=2, offset=0, sigma=0.01):
        # Importing the renderer selects cuda_ad_mono, even before rendering.
        import numpy as np
        from Render._voxel_renderer import parse_args, render_spectrum
        from Render.scene_layout import SceneLayout, save_scene_layout

        root = Path(self.enterContext(TemporaryDirectory()))
        materials = root / "materials"
        materials.mkdir()
        (materials / "map.json").write_text(
            '{"bits_per_index": 4, "material_to_index": {"bulk": 0}}', encoding="utf-8"
        )
        (materials / "bulk.csv").write_text(
            "wavelength_nm,sigma_t_per_layer,albedo\n"
            + "".join(f"{nm},{sigma},{albedo}\n" for nm in range(400, 701, 10)),
            encoding="utf-8",
        )
        np.savez(
            root / "cube.npz", bits_per_index=4, shape_zyx=(4, 4, 4),
            material_indices_packed=np.zeros((4, 4, 2), dtype=np.uint8),
        )
        save_scene_layout(root / "scene.json", SceneLayout(
            volume_center=(0, 0, offset), volume_rotation_degrees_xyz=(0, 0, 0),
            camera_position=(0, 0, offset + (2 if rectangle else 20)),
            camera_target=(0, 0, offset), camera_up=(0, 1, 0),
            camera_fov_degrees=40 if rectangle else 3,
            environment_d65_scale=0 if rectangle else 2,
            camera_light=rectangle, area_light_size=(3, 3), area_light_d65_scale=5,
        ))
        argv = [
            "render_voxel", "--integrator", integrator, "--hide-emitters", "--max-depth", str(depth),
            "--voxel-npz", str(root / "cube.npz"), "--scene-config", str(root / "scene.json"),
            "--material-map", str(materials / "map.json"), "--material-dir", str(materials),
            "--xy-dpi", "254", "--layer-thickness-um", "100",  # 100 µm on all axes
            "--width", "48", "--height", "48", "--spp", str(spp), "--seed", "61000",
        ]
        with patch("sys.argv", argv):
            args = parse_args()
        radiance, _ = render_spectrum(args, (15,))
        self.assertEqual(radiance.shape, (1, 48, 48, 1))
        return radiance[0, :, :, 0]

    def test_non_square_spp(self):
        for mode in ("prbvolpath", "forward", "backward"):
            with self.subTest(integrator=mode):
                image = self.render_cube(0.8, 37, integrator=mode)
                self.assertGreater(image.mean(), 0)

    def test_single_scattering_radiance(self):
        from Render._voxel_renderer import D65_BAND_AVERAGES

        albedo = 0.6

        # Central rays cross both Z faces. The normalized HG phase integrates
        # constant incident radiance to L_env, attenuated by at most one cube
        # diagonal. Integrating extinction toward the camera gives 1-exp(-tau).
        tau = 4 * 0.01
        scale = 2 * D65_BAND_AVERAGES[15] * albedo
        lower = scale * (1 - math.exp(-tau)) * math.exp(-math.sqrt(3) * tau)
        max_secant = math.sqrt(1 + 2 * math.tan(math.radians(1.5)) ** 2)
        upper = scale * (1 - math.exp(-tau * max_secant))
        # Allow 5% Monte Carlo noise beyond the physical bounds on the mean.
        for mode in ("forward", "backward"):
            with self.subTest(integrator=mode):
                image = self.render_cube(albedo, spp=1024, integrator=mode)
                mean = float(image[6:-6, 6:-6].mean())
                self.assertGreaterEqual(mean, 0.95 * lower)
                self.assertLessEqual(mean, 1.05 * upper)

    def test_rectangle_matches_camera_estimator(self):
        # Compare raw radiance before metering.
        reference = self.render_cube(0.8, 256, rectangle=True, integrator="prbvolpath")
        self.assertGreater(reference.mean(), 0)
        for mode in ("forward", "backward"):
            with self.subTest(integrator=mode):
                # 48² × 4096 exceeds the wave size; check the last wave too.
                image = self.render_cube(0.8, 4096, rectangle=True, integrator=mode)
                self.assertAlmostEqual(float(image.mean() / reference.mean()), 1., delta=0.12)
                self.assertGreater(image[-5:].mean(), 0)

    def test_forward_rectangle_uses_box(self):
        from Render import volume_paths

        with patch.object(volume_paths, "_rectangle_box", wraps=volume_paths._rectangle_box) as box:
            self.render_cube(0.8, 64, rectangle=True)
            box.assert_called_once()

    def test_box_importance_flux(self):
        # Compare the incident flux (before volume scattering) for a rotated,
        # translated non-cubic box. The lamp faces the box from an oblique angle.
        from types import SimpleNamespace
        import drjit as dr
        import mitsuba as mi
        from Render.volume_paths import _enter_box, _rectangle_box, _rectangle_point

        layout = SimpleNamespace(
            area_light_position=(5, 5, 7), area_light_target=(1, -1, 2),
            area_light_up=(0, 1, 0), area_light_size=(3, 4),
        )
        box = (mi.ScalarTransform4f().translate([1, -1, 2])
               @ mi.ScalarTransform4f().rotate([0, 0, 1], 20)
               @ mi.ScalarTransform4f().scale([4, 2, 3])
               @ mi.ScalarTransform4f().translate([-.5, -.5, -.5]))
        transform, inverse = mi.Transform4f(box), mi.Transform4f(box.inverse())
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed(43, 1 << 20)
        # Cosine emission is an independent reference only for this flux test.
        origin, frame, area = _rectangle_point(sampler, layout, 1.)
        direction = frame @ mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
        _, hit = _enter_box(inverse @ origin, inverse @ direction)
        baseline = dr.select(hit, math.pi * area, 0.)
        p, d, flux = _rectangle_box(sampler, layout, 1., inverse, transform, 24., 1.)
        self.assertTrue(dr.all(dr.all((p >= 0) & (p <= 1))))
        self.assertTrue(dr.all(dr.any((p == 0) | (p == 1))))
        self.assertTrue(dr.all(dr.abs(dr.norm(d) - 1) < 1e-5))
        self.assertTrue(dr.all(dr.isfinite(flux) & (flux > 0)))
        self.assertAlmostEqual(float((dr.mean(flux) / dr.mean(baseline))[0]), 1., delta=.035)

    def test_translation_preserves_rectangle_shadow_direction(self):
        # Move emitter, camera and optically thick cube together. Treating a
        # direction as a point would translate it again in local coordinates.
        import numpy as np

        kwargs = dict(rectangle=True, integrator="backward", sigma=0.8, depth=4)
        a = self.render_cube(0.8, 256, **kwargs)
        b = self.render_cube(0.8, 256, offset=5, **kwargs)
        self.assertGreater(float(a.mean()), 0)
        self.assertLess(float(np.abs(a - b).mean()), 0.01 * float(a.mean()))

    def test_hidden_environment_needs_scattering(self):
        for mode in ("forward", "backward"):
            with self.subTest(integrator=mode):
                self.assertFalse(self.render_cube(0, 64, integrator=mode).any())
                self.assertFalse(self.render_cube(1, 64, integrator=mode, depth=1).any())
