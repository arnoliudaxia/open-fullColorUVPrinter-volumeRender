import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from Render.vox4.volume import load_volume


MATERIALS = Path(__file__).resolve().parents[1] / "config" / "Material"


class Vox4VolumeTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.npz = root / "voxels.npz"
        self.mapping = root / "map.json"

    def write_map(self, mapping, bits=4):
        self.mapping.write_text(json.dumps({
            "bits_per_index": bits, "material_to_index": mapping,
        }), encoding="utf-8")

    def write_volume(self, packed, nx):
        packed = np.asarray(packed, dtype=np.uint8)
        np.savez_compressed(
            self.npz, bits_per_index=np.uint8(4), material_indices_packed=packed,
            shape_zyx=np.array((*packed.shape[:2], nx), dtype=np.uint32),
        )

    def test_project_map_preserves_zyx_and_nibble_order(self):
        self.write_volume([[[0x10, 0x02], [0x43, 0x00]],
                           [[0x32, 0x04], [0x21, 0x03]]], 3)
        volume = load_volume(self.npz, MATERIALS / "material_index.json")
        self.assertEqual(volume.dtype, np.uint8)
        self.assertTrue(volume.flags.c_contiguous)
        np.testing.assert_array_equal(volume, [
            [[4, 2, 0], [1, 3, 4]],
            [[0, 1, 3], [2, 0, 1]],
        ])

    def test_diy_transparent_is_not_air(self):
        self.write_volume([[[0x50, 0x21, 0x43, 0x06]]], 8)
        volume = load_volume(self.npz, MATERIALS / "diy_material_index.json")
        np.testing.assert_array_equal(volume, [[[6, 5, 0, 1, 2, 4, 3, 6]]])

    def test_aliases_use_indices_not_json_order(self):
        for names in ("cyan magenta yellow black white clear air", "C M Y K W E A"):
            with self.subTest(names=names):
                self.write_map(dict(zip(names.split(), range(6, -1, -1))))
                self.write_volume([[[0x56, 0x34, 0x12, 0x00]]], 7)
                np.testing.assert_array_equal(load_volume(self.npz, self.mapping),
                                              [[[0, 1, 2, 3, 4, 5, 6]]])

    def test_unsupported_only_when_used_not_padding(self):
        self.write_map({"diy_special": 0, "clear": 1})
        self.write_volume([[[0x01]]], 1)
        np.testing.assert_array_equal(load_volume(self.npz, self.mapping), [[[5]]])
        self.write_volume([[[0x01]]], 2)
        with self.assertRaisesRegex(ValueError, "unsupported.*diy_special.*0"):
            load_volume(self.npz, self.mapping)

    def test_bad_indices_and_padding(self):
        self.write_map({"air": 0, "cyan": 1})
        for byte, nx, error in ((0x10, 1, "padding"), (0x0F, 1, "unmapped.*15"),
                                (0x20, 2, "unmapped.*2")):
            with self.subTest(byte=byte, nx=nx):
                self.write_volume([[[byte]]], nx)
                with self.assertRaisesRegex(ValueError, error):
                    load_volume(self.npz, self.mapping)

    def test_invalid_material_map(self):
        self.write_volume([[[0]]], 1)
        for mapping in ({}, {"air": 0, "cyan": 0}, {"air": 1}, {"air": -1},
                        {"air": 0.5}, {"air": False}, {str(i): i for i in range(17)}):
            with self.subTest(mapping=mapping):
                self.write_map(mapping)
                with self.assertRaisesRegex(ValueError, "material"):
                    load_volume(self.npz, self.mapping)
        self.write_map({"air": 0}, bits=8)
        with self.assertRaisesRegex(ValueError, "bits_per_index"):
            load_volume(self.npz, self.mapping)

    def test_invalid_archive(self):
        self.write_map({"air": 0})
        valid = dict(bits_per_index=4, shape_zyx=(1, 1, 2),
                     material_indices_packed=np.zeros((1, 1, 1), dtype=np.uint8))
        for key in valid:
            with self.subTest(missing=key):
                np.savez(self.npz, **{k: v for k, v in valid.items() if k != key})
                with self.assertRaisesRegex(ValueError, key):
                    load_volume(self.npz, self.mapping)
        for key, value, error in (
            ("bits_per_index", 8, "bits_per_index"),
            ("bits_per_index", [4], "bits_per_index"),
            ("shape_zyx", (1, 2), "shape_zyx"),
            ("shape_zyx", (1, 1, 0), "shape_zyx"),
            ("shape_zyx", (1, 1, 2.5), "shape_zyx"),
            ("shape_zyx", (1, 1, 3), "packed"),
            ("material_indices_packed", np.zeros((1, 1, 1), dtype=np.int8), "uint8"),
        ):
            with self.subTest(key=key, value=value):
                np.savez(self.npz, **{**valid, key: value})
                with self.assertRaisesRegex(ValueError, error):
                    load_volume(self.npz, self.mapping)
