"""Core I/O and camera helpers for Graphdeco-style 3D Gaussian Splatting.

This module intentionally has no PyTorch/gsplat dependency.  It can therefore
be used to inspect and validate a trained PLY before loading the CUDA renderer.
The companion CLI is :mod:`utility.render_gaussian_splat`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Sequence

import numpy as np


_PLY_SCALAR_DTYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


@dataclass(frozen=True)
class GaussianCloud:
    """Raw and decoded parameters from a Graphdeco 3DGS PLY.

    ``sh_coefficients`` has shape ``(N, K, 3)`` with coefficient zero first.
    Scales and opacities remain in their trained pre-activation form so callers
    can decide when and where to activate them.  Quaternions are normalized and
    use the ``(w, x, y, z)`` convention expected by gsplat.
    """

    means: np.ndarray
    quaternions: np.ndarray
    log_scales: np.ndarray
    opacity_logits: np.ndarray
    sh_coefficients: np.ndarray
    source_path: Path

    @property
    def count(self) -> int:
        return int(self.means.shape[0])

    @property
    def sh_degree(self) -> int:
        coefficient_count = int(self.sh_coefficients.shape[1])
        return math.isqrt(coefficient_count) - 1

    def scales(self) -> np.ndarray:
        values = np.exp(self.log_scales.astype(np.float64))
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError("activated Gaussian scales must be finite and positive")
        return values.astype(np.float32)

    def opacities(self) -> np.ndarray:
        logits = self.opacity_logits.astype(np.float64)
        values = np.empty_like(logits)
        positive = logits >= 0.0
        values[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        exponential = np.exp(logits[~positive])
        values[~positive] = exponential / (1.0 + exponential)
        return values.astype(np.float32)

    def subset(self, selection: np.ndarray) -> GaussianCloud:
        selection = np.asarray(selection)
        if selection.dtype != np.bool_ or selection.shape != (self.count,):
            raise ValueError(f"selection must be bool with shape ({self.count},)")
        return GaussianCloud(
            means=np.ascontiguousarray(self.means[selection]),
            quaternions=np.ascontiguousarray(self.quaternions[selection]),
            log_scales=np.ascontiguousarray(self.log_scales[selection]),
            opacity_logits=np.ascontiguousarray(self.opacity_logits[selection]),
            sh_coefficients=np.ascontiguousarray(self.sh_coefficients[selection]),
            source_path=self.source_path,
        )


@dataclass(frozen=True)
class GaussianNormalization:
    source_bounds_min: np.ndarray
    source_bounds_max: np.ndarray
    source_center: np.ndarray
    source_extent: np.ndarray
    world_center: np.ndarray
    target_longest_extent: float
    uniform_scale: float

    def transform_means(self, means: np.ndarray) -> np.ndarray:
        transformed = (
            (np.asarray(means, dtype=np.float64) - self.source_center)
            * self.uniform_scale
            + self.world_center
        )
        return np.ascontiguousarray(transformed.astype(np.float32))


def _read_ply_header(stream: BinaryIO) -> tuple[int, np.dtype, int]:
    first = stream.readline()
    if first != b"ply\n":
        raise ValueError("not a PLY file (missing 'ply' magic line)")

    format_name: str | None = None
    vertex_count: int | None = None
    vertex_properties: list[tuple[str, str]] = []
    current_element: str | None = None
    other_nonempty_elements: list[str] = []

    for line_number in range(2, 100_001):
        raw = stream.readline()
        if not raw:
            raise ValueError("truncated PLY header")
        try:
            line = raw.decode("ascii").strip()
        except UnicodeDecodeError as error:
            raise ValueError("PLY header must be ASCII") from error
        if line == "end_header":
            break
        if not line or line.startswith("comment ") or line.startswith("obj_info "):
            continue
        fields = line.split()
        if fields[0] == "format":
            if len(fields) != 3 or fields[2] != "1.0":
                raise ValueError(f"unsupported PLY format declaration: {line!r}")
            format_name = fields[1]
        elif fields[0] == "element":
            if len(fields) != 3:
                raise ValueError(f"invalid PLY element declaration: {line!r}")
            current_element = fields[1]
            try:
                count = int(fields[2])
            except ValueError as error:
                raise ValueError(f"invalid PLY element count: {line!r}") from error
            if count < 0:
                raise ValueError(f"negative PLY element count: {line!r}")
            if current_element == "vertex":
                if vertex_count is not None:
                    raise ValueError("PLY contains multiple vertex elements")
                vertex_count = count
            elif count:
                other_nonempty_elements.append(current_element)
        elif fields[0] == "property":
            if current_element != "vertex":
                continue
            if len(fields) >= 2 and fields[1] == "list":
                raise ValueError("list-valued vertex properties are unsupported")
            if len(fields) != 3:
                raise ValueError(f"invalid PLY property declaration: {line!r}")
            scalar_type, name = fields[1], fields[2]
            if scalar_type not in _PLY_SCALAR_DTYPES:
                raise ValueError(f"unsupported PLY scalar type {scalar_type!r}")
            if any(previous_name == name for previous_name, _ in vertex_properties):
                raise ValueError(f"duplicate PLY vertex property {name!r}")
            vertex_properties.append((name, _PLY_SCALAR_DTYPES[scalar_type]))
        else:
            raise ValueError(f"unsupported PLY header statement: {line!r}")
    else:
        raise ValueError("PLY header is unreasonably long")

    if format_name != "binary_little_endian":
        raise ValueError(
            "only binary_little_endian PLY is supported; "
            f"got {format_name!r}"
        )
    if vertex_count is None or vertex_count <= 0:
        raise ValueError("PLY must contain a non-empty vertex element")
    if other_nonempty_elements:
        raise ValueError(
            "non-vertex PLY elements are unsupported: "
            + ", ".join(other_nonempty_elements)
        )
    if not vertex_properties:
        raise ValueError("PLY vertex element has no scalar properties")
    return vertex_count, np.dtype(vertex_properties), stream.tell()


def _indexed_property_names(
    names: set[str], prefix: str, *, required: bool = True
) -> list[str]:
    indexed: list[tuple[int, str]] = []
    for name in names:
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if suffix.isdecimal():
            indexed.append((int(suffix), name))
    indexed.sort()
    if not indexed:
        if required:
            raise ValueError(f"PLY has no {prefix}<index> properties")
        return []
    expected = list(range(len(indexed)))
    actual = [index for index, _ in indexed]
    if actual != expected:
        raise ValueError(
            f"PLY {prefix} property indices must be contiguous from zero; got {actual}"
        )
    return [name for _, name in indexed]


def read_graphdeco_ply(path: Path | str) -> GaussianCloud:
    """Load a canonical Graphdeco 3DGS binary PLY by property name."""

    source_path = Path(path).resolve()
    with source_path.open("rb") as stream:
        vertex_count, dtype, payload_offset = _read_ply_header(stream)
        expected_size = payload_offset + vertex_count * dtype.itemsize
        actual_size = source_path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"PLY payload size mismatch: expected {expected_size} bytes, "
                f"found {actual_size}"
            )
        records = np.fromfile(stream, dtype=dtype, count=vertex_count)
    if records.shape != (vertex_count,):
        raise ValueError("truncated PLY vertex payload")

    names = set(dtype.names or ())
    required = {
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    }
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"PLY is missing required 3DGS properties: {missing}")

    means = np.column_stack([records[name] for name in ("x", "y", "z")]).astype(
        np.float32, copy=False
    )
    dc = np.column_stack(
        [records[name] for name in ("f_dc_0", "f_dc_1", "f_dc_2")]
    ).astype(np.float32, copy=False)
    rest_names = _indexed_property_names(names, "f_rest_", required=False)
    if len(rest_names) % 3:
        raise ValueError(
            f"PLY has {len(rest_names)} f_rest values; expected a multiple of three"
        )
    rest_per_channel = len(rest_names) // 3
    coefficient_count = rest_per_channel + 1
    degree = math.isqrt(coefficient_count) - 1
    if degree < 0 or (degree + 1) ** 2 != coefficient_count:
        raise ValueError(
            f"SH coefficient count per channel is {coefficient_count}, not a square"
        )
    if rest_names:
        rest_flat = np.column_stack([records[name] for name in rest_names]).astype(
            np.float32, copy=False
        )
        rest = rest_flat.reshape(vertex_count, 3, rest_per_channel).transpose(0, 2, 1)
        sh_coefficients = np.concatenate([dc[:, np.newaxis, :], rest], axis=1)
    else:
        sh_coefficients = dc[:, np.newaxis, :]

    opacity_logits = np.asarray(records["opacity"], dtype=np.float32)
    log_scales = np.column_stack(
        [records[name] for name in ("scale_0", "scale_1", "scale_2")]
    ).astype(np.float32, copy=False)
    quaternions = np.column_stack(
        [records[name] for name in ("rot_0", "rot_1", "rot_2", "rot_3")]
    ).astype(np.float32, copy=False)

    arrays = (means, dc, sh_coefficients, opacity_logits, log_scales, quaternions)
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("PLY Gaussian parameters contain non-finite values")
    quaternion_norms = np.linalg.norm(quaternions.astype(np.float64), axis=1)
    if np.any(quaternion_norms <= 1e-12):
        raise ValueError("PLY contains a zero-length Gaussian quaternion")
    quaternions = quaternions / quaternion_norms[:, np.newaxis].astype(np.float32)

    return GaussianCloud(
        means=np.ascontiguousarray(means),
        quaternions=np.ascontiguousarray(quaternions),
        log_scales=np.ascontiguousarray(log_scales),
        opacity_logits=np.ascontiguousarray(opacity_logits),
        sh_coefficients=np.ascontiguousarray(sh_coefficients),
        source_path=source_path,
    )


def normalization_from_means(
    means: np.ndarray,
    *,
    world_center: Sequence[float] = (0.0, 0.0, 0.0),
    target_longest_extent: float = 1.0,
) -> GaussianNormalization:
    values = np.asarray(means, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or values.shape[0] == 0:
        raise ValueError("means must have shape (N, 3) with N > 0")
    if not np.all(np.isfinite(values)):
        raise ValueError("means must contain only finite values")
    center = np.asarray(world_center, dtype=np.float64)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("world_center must contain three finite values")
    target_extent = float(target_longest_extent)
    if not math.isfinite(target_extent) or target_extent <= 0.0:
        raise ValueError("target_longest_extent must be finite and positive")
    bounds_min = values.min(axis=0)
    bounds_max = values.max(axis=0)
    extent = bounds_max - bounds_min
    longest = float(extent.max())
    if longest <= 0.0:
        raise ValueError("Gaussian means have zero spatial extent")
    return GaussianNormalization(
        source_bounds_min=bounds_min,
        source_bounds_max=bounds_max,
        source_center=0.5 * (bounds_min + bounds_max),
        source_extent=extent,
        world_center=center,
        target_longest_extent=target_extent,
        uniform_scale=target_extent / longest,
    )


def _vector3(value: Sequence[float], label: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} must contain three finite values")
    return vector


def look_at_view_matrix(
    position: Sequence[float],
    target: Sequence[float],
    up: Sequence[float],
) -> np.ndarray:
    """Return an OpenCV world-to-camera matrix (+X right, +Y down, +Z front)."""

    position_array = _vector3(position, "position")
    target_array = _vector3(target, "target")
    up_array = _vector3(up, "up")
    forward = target_array - position_array
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm <= 1e-12:
        raise ValueError("camera position and target must differ")
    forward /= forward_norm
    right = np.cross(forward, up_array)
    right_norm = float(np.linalg.norm(right))
    if right_norm <= 1e-12:
        raise ValueError("camera up must not be parallel to the viewing direction")
    right /= right_norm
    down = np.cross(forward, right)

    rotation = np.stack([right, down, forward], axis=0)
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rotation.astype(np.float32)
    matrix[:3, 3] = (-rotation @ position_array).astype(np.float32)
    return matrix


def perspective_intrinsics(
    width: int,
    height: int,
    vertical_fov_degrees: float,
) -> np.ndarray:
    """Return pinhole intrinsics for square pixels and a vertical field of view."""

    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")
    fov = float(vertical_fov_degrees)
    if not math.isfinite(fov) or not 1.0 <= fov < 179.0:
        raise ValueError("vertical_fov_degrees must be in [1, 179)")
    focal = 0.5 * height / math.tan(0.5 * math.radians(fov))
    return np.asarray(
        [
            [focal, 0.0, 0.5 * width],
            [0.0, focal, 0.5 * height],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def fibonacci_sphere_camera(
    index: int,
    count: int,
    target: Sequence[float],
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return position and stable up vector for one Fibonacci-sphere view."""

    if count <= 0 or not 0 <= index < count:
        raise ValueError("camera index must be in [0, count)")
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("camera radius must be finite and positive")
    target_array = _vector3(target, "target")
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    z = 1.0 - 2.0 * (index + 0.5) / count
    radial = math.sqrt(max(0.0, 1.0 - z * z))
    azimuth = golden_angle * index
    direction = np.asarray(
        [radial * math.cos(azimuth), radial * math.sin(azimuth), z],
        dtype=np.float64,
    )
    position = target_array + radius * direction
    up = np.asarray([0.0, 0.0, 1.0] if abs(z) < 0.99 else [0.0, 1.0, 0.0])
    return position, up
