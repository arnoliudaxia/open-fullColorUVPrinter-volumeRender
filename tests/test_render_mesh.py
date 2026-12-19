"""Regression tests; run with the Mitsuba environment used by render_mesh.py."""
from __future__ import annotations

import argparse
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mitsuba as mi
import numpy as np
from PIL import Image
import trimesh

from Render import render_mesh as renderer


class UnlitMeshTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.color = np.array([64, 128, 192], dtype=np.uint8)
        self.obj = self.root / "plane.obj"
        self.obj.write_text(
            "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\n"
            "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
            "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
        )
        self.texture = Image.fromarray(np.tile(self.color, (2, 2, 1)))
        self.texture.save(self.root / "texture.png")
        self.config = {
            "mesh": {
                "obj": "plane.obj", "texture": "texture.png",
                "center": [0, 0, 0], "rotation_degrees_xyz": [0, 0, 0],
                "longest_extent": 2,
            },
            "camera": {
                "position": [0, 0, 3], "target": [0, 0, 0],
                "up": [0, 1, 0], "fov_degrees": 50,
            },
            "environment": {"type": "constant", "radiance_rgb": [1, 1, 1], "scale": 0},
            "material": {"type": "principled", "roughness": 0.5, "metallic": 0},
        }
        self.args = argparse.Namespace(
            width=32, height=32, spp=16, seed=123,
            integrator="unlit", max_depth=12, show_emitters=False,
        )

    def test_non_square_spp(self):
        with patch("sys.argv", ["render_mesh", "--spp", "37"]):
            self.assertEqual(renderer.parse_args().spp, 37)

    def render(self, config=None):
        scene, sensor, _ = renderer.build_scene(
            self.args, self.root / "scene.json", config or self.config
        )
        rgb = np.asarray(mi.render(scene, sensor=sensor, spp=16, seed=123))
        mask = renderer.render_surface_mask(
            renderer.SurfaceMaskIntegrator(), scene, sensor, self.args
        )
        return rgb, mask

    def assert_base_color(self, rgb, mask):
        expected = renderer.srgb_to_linear(self.color.astype(np.float32) / 255)
        # File-backed bitmap textures use half precision internally.
        np.testing.assert_allclose(
            rgb, mask[..., None] * expected, atol=3e-4,
        )
        png_pixel = np.rint(renderer.linear_to_srgb(rgb[16, 16]) * 255).astype(np.uint8)
        np.testing.assert_array_equal(png_pixel, self.color)
        self.assertEqual(float(mask[0, 0]), 0)
        self.assertEqual(float(mask[16, 16]), 1)
        self.assertTrue(np.any((mask > 0) & (mask < 1)))

    def test_defaults_to_unlit(self):
        with patch("sys.argv", ["render_mesh.py"]):
            self.assertEqual(renderer.parse_args().integrator, "unlit")

    def test_texture_color_ignores_lighting_and_material(self):
        rgb, mask = self.render()
        self.assert_base_color(rgb, mask)
        changed = copy.deepcopy(self.config)
        changed["environment"].update(radiance_rgb=[10, 0.1, 3], scale=100)
        changed["material"].update(roughness=0, metallic=1)
        self.args.show_emitters = True  # Ignored in unlit mode, including background.
        other, other_mask = self.render(changed)
        np.testing.assert_array_equal(other, rgb)
        np.testing.assert_array_equal(other_mask, mask)

    def test_backfaces_and_tilt_do_not_shade_texture(self):
        for rotation in ([0, 180, 0], [0, 45, 0]):
            with self.subTest(rotation=rotation):
                self.config["mesh"]["rotation_degrees_xyz"] = rotation
                self.assert_base_color(*self.render())

    def test_vertex_colors(self):
        color = " ".join(str(float(c) / 255) for c in self.color)
        self.obj.write_text(
            "\n".join(f"v {p} {color}" for p in ("-1 -1 0", "1 -1 0", "1 1 0", "-1 1 0"))
            + "\nf 1 2 3\nf 1 3 4\n"
        )
        self.config["mesh"]["color_source"] = "vertex_color"
        self.assert_base_color(*self.render())

    def test_glb_texture_srgb_decode(self):
        mesh = trimesh.Trimesh(
            vertices=[[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
            faces=[[0, 1, 2], [0, 2, 3]], process=False,
        )
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=self.texture, metallicFactor=1, roughnessFactor=0.1,
            ),
        )
        mesh.export(self.root / "plane.glb")
        self.config["mesh"]["glb"] = "plane.glb"
        self.assert_base_color(*self.render())

    def test_path_mode_still_available(self):
        self.args.integrator = "path"
        rgb, mask = self.render()  # With no illumination, the path result is black.
        np.testing.assert_array_equal(rgb, np.zeros_like(rgb))
        self.assertEqual(float(mask[16, 16]), 1)


if __name__ == "__main__":
    unittest.main()
