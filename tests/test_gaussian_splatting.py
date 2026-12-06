from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from utility.gaussian_splatting import (
    look_at_view_matrix,
    normalization_from_means,
    perspective_intrinsics,
    read_graphdeco_ply,
)
from utility.render_gaussian_splat import reset_output_directory


class GaussianSplattingTest(unittest.TestCase):
    def test_graphdeco_channel_major_sh_and_activations(self) -> None:
        properties = [
            "x",
            "y",
            "z",
            "f_dc_0",
            "f_dc_1",
            "f_dc_2",
            *[f"f_rest_{index}" for index in range(9)],
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        ]
        dtype = np.dtype([(name, "<f4") for name in properties])
        records = np.zeros(2, dtype=dtype)
        records["x"] = [0.0, 2.0]
        records["y"] = [1.0, 3.0]
        records["z"] = [2.0, 4.0]
        for index in range(3):
            records[f"f_dc_{index}"] = 10.0 + index
        for index in range(9):
            records[f"f_rest_{index}"] = float(index)
        records["opacity"] = 0.0
        records["scale_0"] = np.log(1.0)
        records["scale_1"] = np.log(2.0)
        records["scale_2"] = np.log(3.0)
        records["rot_0"] = 2.0

        header = "\n".join(
            [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 2",
                *[f"property float {name}" for name in properties],
                "end_header",
                "",
            ]
        ).encode("ascii")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            with path.open("wb") as stream:
                stream.write(header)
                records.tofile(stream)
            cloud = read_graphdeco_ply(path)

        self.assertEqual(cloud.count, 2)
        self.assertEqual(cloud.sh_degree, 1)
        np.testing.assert_array_equal(cloud.sh_coefficients[0, 0], [10, 11, 12])
        np.testing.assert_array_equal(cloud.sh_coefficients[0, 1], [0, 3, 6])
        np.testing.assert_array_equal(cloud.sh_coefficients[0, 2], [1, 4, 7])
        np.testing.assert_array_equal(cloud.sh_coefficients[0, 3], [2, 5, 8])
        np.testing.assert_allclose(cloud.opacities(), 0.5)
        np.testing.assert_allclose(cloud.scales(), [[1, 2, 3], [1, 2, 3]])
        np.testing.assert_allclose(cloud.quaternions[:, 0], 1.0)

    def test_camera_projects_target_center_right_and_up(self) -> None:
        view = look_at_view_matrix([0, 0, 2], [0, 0, 0], [0, 1, 0])
        intrinsics = perspective_intrinsics(640, 480, 40)

        def project(point: list[float]) -> np.ndarray:
            camera = view @ np.asarray([*point, 1.0])
            return np.asarray(
                [
                    intrinsics[0, 0] * camera[0] / camera[2] + intrinsics[0, 2],
                    intrinsics[1, 1] * camera[1] / camera[2] + intrinsics[1, 2],
                ]
            )

        np.testing.assert_allclose(project([0, 0, 0]), [320, 240])
        self.assertGreater(project([1, 0, 0])[0], 320)
        self.assertLess(project([0, 1, 0])[1], 240)

    def test_output_directory_is_cleared_with_input_protection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            stale = output / "view_99" / "stale.txt"
            stale.parent.mkdir(parents=True)
            stale.write_text("stale", encoding="utf-8")
            result = reset_output_directory(output)
            self.assertEqual(result, output.resolve())
            self.assertEqual(list(result.iterdir()), [])

            protected = output / "point_cloud.ply"
            protected.write_bytes(b"input")
            with self.assertRaisesRegex(ValueError, "contains input file"):
                reset_output_directory(output, protected_files=(protected,))
            self.assertTrue(protected.is_file())

    def test_normalization_uses_longest_mean_extent(self) -> None:
        means = np.asarray([[-2, 0, 1], [2, 2, 2]], dtype=np.float32)
        normalization = normalization_from_means(
            means, world_center=[1, 2, 3], target_longest_extent=2
        )
        transformed = normalization.transform_means(means)
        np.testing.assert_allclose(np.ptp(transformed, axis=0), [2, 1, 0.5])
        np.testing.assert_allclose(
            0.5 * (transformed.min(axis=0) + transformed.max(axis=0)),
            [1, 2, 3],
        )


if __name__ == "__main__":
    unittest.main()
