import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from Render.scene_layout import (
    DEFAULT_SCENE_LAYOUT,
    load_scene_layout,
    resolve_lighting,
    save_scene_layout,
    scene_layout_from_dict,
    with_camera_light,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIGHT = {
    "type": "camera_rectangle_d65",
    "size": [3.0, 3.0],
    "scale": 5.0,
    "auto_meter": True,
}
FIXED_LIGHT = {
    "type": "rectangle_d65",
    "position": [1, 2, 3],
    "target": [0, 0, 0],
    "up": [0, 0, 1],
    "size": [2, 4],
    "scale": 1.5,
}


class SceneLayoutTest(unittest.TestCase):
    def setUp(self):
        self.scene = {
            "schema_version": 1,
            "coordinate_space": "largest_extent",
            "volume": {"center": [1, 2, 3], "rotation_degrees_xyz": [10, 0, 40]},
            "camera": {
                "position": [6, -3, 4],
                "target": [1, 7, -1],
                "up": [0, 1, 0],
                "fov_degrees": 48,
            },
        }

    def assert_default_light(self, layout):
        self.assertIs(layout.camera_light, True)
        self.assertIs(layout.auto_meter, True)
        self.assertEqual(layout.environment_d65_scale, 0.0)
        self.assertEqual(layout.area_light_target, layout.camera_target)
        self.assertEqual(layout.area_light_up, layout.camera_up)
        self.assertEqual(layout.area_light_size, (3.0, 3.0))
        self.assertEqual(layout.area_light_d65_scale, 5.0)
        self.assertEqual(layout.to_dict()["area_light"], DEFAULT_LIGHT)

    def test_default_layout_and_shipped_files(self):
        self.assert_default_light(DEFAULT_SCENE_LAYOUT)
        self.assertEqual(
            load_scene_layout(ROOT / "config/Scene/default_scene_layout.json"),
            DEFAULT_SCENE_LAYOUT,
        )
        for path in (
            ROOT / "config/Scene/default_scene_layout.json",
            ROOT / "examples/Part0OnWhiteNoBlack/part0_layout.json",
        ):
            with self.subTest(path=path):
                layout = load_scene_layout(path)
                self.assert_default_light(layout)
                self.assertEqual(json.loads(path.read_text()), layout.to_dict())
                for actual, camera in zip(
                    layout.area_light_position, layout.camera_position, strict=True
                ):
                    self.assertAlmostEqual(actual, 1.1 * camera)

    def test_optional_camera_aspect_ratio_round_trip(self):
        legacy = scene_layout_from_dict(self.scene)
        self.assertIsNone(legacy.camera_aspect_ratio)
        self.assertNotIn("aspect_ratio", legacy.to_dict()["camera"])
        for ratio in ("1:1", "4:3", "3:4", "16:9", "9:16", "21:9", "1920:1080"):
            with self.subTest(ratio=ratio):
                self.scene["camera"]["aspect_ratio"] = ratio
                layout = scene_layout_from_dict(self.scene)
                self.assertEqual(layout, replace(legacy, camera_aspect_ratio=ratio))
                self.assertEqual(layout.to_dict()["camera"], self.scene["camera"])
                self.assertEqual(scene_layout_from_dict(layout.to_dict()), layout)

    def test_invalid_camera_aspect_ratio(self):
        for ratio in (1, True, [4, 3], "", "4/3", "0:1", "1:0", "-1:2", "1.5:1",
                      "1:2:3", "4 : 3", "4:3\n", "01:1"):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "camera.aspect_ratio"):
                self.scene["camera"]["aspect_ratio"] = ratio
                scene_layout_from_dict(self.scene)

    def test_omitted_lighting_and_camera_light_defaults(self):
        layout = scene_layout_from_dict(self.scene)
        self.assert_default_light(layout)
        self.assertEqual(layout.area_light_position, (6.5, -4.0, 4.5))
        self.scene["area_light"] = {"type": "camera_rectangle_d65"}
        self.assertEqual(scene_layout_from_dict(self.scene), layout)

    def test_custom_camera_light_round_trip_and_follow(self):
        self.scene["area_light"] = dict(
            DEFAULT_LIGHT, size=[1, 4], scale=2, auto_meter=False
        )
        layout = scene_layout_from_dict(self.scene)
        self.assertTrue(layout.camera_light)
        self.assertIs(layout.auto_meter, False)
        self.assertEqual(layout.area_light_size, (1.0, 4.0))
        self.assertEqual(layout.area_light_d65_scale, 2.0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.json"
            save_scene_layout(path, layout)
            self.assertEqual(load_scene_layout(path), layout)
            saved = json.loads(path.read_text())
        self.assertEqual(saved["area_light"], self.scene["area_light"])
        saved["camera"].update(position=[-4, 7, 9], up=[0, 0, 1])
        moved = scene_layout_from_dict(saved)
        self.assertEqual(moved.area_light_position, (-4.5, 7.0, 10.0))
        self.assertEqual(moved.area_light_up, (0, 0, 1))
        self.assertEqual(
            moved, replace(layout, camera_position=(-4, 7, 9), camera_up=(0, 0, 1))
        )

    def test_explicit_environment_only_never_adds_a_light(self):
        for scale in (0, 1.25):
            with self.subTest(scale=scale):
                self.scene["environment"] = {"type": "constant_d65", "scale": scale}
                layout = scene_layout_from_dict(self.scene)
                self.assertFalse(layout.camera_light)
                self.assertFalse(layout.auto_meter)
                self.assertIsNone(layout.area_light_position)
                self.assertEqual(layout.to_dict(), self.scene)

    def test_fixed_rectangle_with_and_without_environment(self):
        self.scene["area_light"] = FIXED_LIGHT
        for scale in (None, 1.25):
            with self.subTest(scale=scale):
                scene = self.scene.copy()
                if scale is not None:
                    scene["environment"] = {"type": "constant_d65", "scale": scale}
                layout = scene_layout_from_dict(scene)
                self.assertFalse(layout.camera_light)
                self.assertFalse(layout.auto_meter)
                self.assertEqual(layout.environment_d65_scale, scale or 0.0)
                self.assertEqual(layout.to_dict()["area_light"], FIXED_LIGHT)
                self.assertEqual(scene_layout_from_dict(layout.to_dict()), layout)
        self.scene["area_light"] = dict(FIXED_LIGHT, scale=0)
        self.assertEqual(scene_layout_from_dict(self.scene).area_light_d65_scale, 0)

    def test_force_camera_light_replaces_legacy_lighting_only(self):
        expected = scene_layout_from_dict(self.scene)
        self.scene["environment"] = {"type": "constant_d65", "scale": 1.0}
        self.scene["area_light"] = FIXED_LIGHT
        original = scene_layout_from_dict(self.scene)
        self.assertEqual(with_camera_light(original), expected)
        self.assertEqual(original.to_dict(), self.scene)

    def test_light_decides_path_and_clears_inactive_settings(self):
        area = resolve_lighting(DEFAULT_SCENE_LAYOUT, None)
        self.assertEqual((area.light, area.integrator), ("area", "forward"))
        env = resolve_lighting(area, "environment")
        self.assertEqual((env.light, env.integrator), ("environment", "backward"))
        self.assertEqual(env.environment_d65_scale, 1.0)
        self.assertFalse(env.camera_light or env.auto_meter)
        self.assertIsNone(env.area_light_position)
        self.assertNotIn("area_light", env.to_dict())
        self.assertEqual(resolve_lighting(env, "area"), area)

    def test_fixed_lamp_and_mixed_light_selection(self):
        self.scene["area_light"] = FIXED_LIGHT
        fixed = scene_layout_from_dict(self.scene)
        self.assertEqual(resolve_lighting(fixed, None).integrator, "forward")
        both = replace(fixed, environment_d65_scale=1.25)
        with self.assertRaisesRegex(ValueError, "Mixed lighting"):
            resolve_lighting(both, None)
        self.assertEqual(resolve_lighting(both, "area"), fixed)
        env = resolve_lighting(both, "environment")
        self.assertEqual(env.environment_d65_scale, 1.25)
        self.assertEqual(env.integrator, "backward")
        self.assertEqual(resolve_lighting(replace(both, area_light_d65_scale=0), None), env)

    def test_explicit_light_preserves_matching_scene_parameters(self):
        self.scene["area_light"] = dict(DEFAULT_LIGHT, size=[1, 4], scale=2, auto_meter=False)
        custom = scene_layout_from_dict(self.scene)
        self.assertEqual(resolve_lighting(custom, "area"), custom)
        env = replace(resolve_lighting(custom, "environment"), environment_d65_scale=0.5)
        self.assertEqual(resolve_lighting(env, "environment"), env)
        self.assertEqual(resolve_lighting(env, None), env)

    def test_invalid_camera_light(self):
        for changes in (
            {"scale": 0},
            {"scale": -1},
            {"scale": float("inf")},
            {"size": [0, 2]},
            {"auto_meter": "false"},
            {"auto_meter": 1},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                scene_layout_from_dict(
                    dict(self.scene, area_light=DEFAULT_LIGHT | changes)
                )
        self.scene["environment"] = {"type": "constant_d65", "scale": 0.01}
        self.scene["area_light"] = dict(DEFAULT_LIGHT, auto_meter=False)
        with self.assertRaisesRegex(ValueError, "environment.scale"):
            scene_layout_from_dict(self.scene)


if __name__ == "__main__":
    unittest.main()
