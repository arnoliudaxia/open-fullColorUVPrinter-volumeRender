#!/usr/bin/env python3
"""Build print-resolution occupancy for a watertight mesh.

Interior/exterior is decided by even-odd ray casting along the voxel Z axis
against the watertight triangle mesh, instead of a convex-hull approximation.
By default all occupied voxels are active; an optional physical shell depth can
restrict downstream optimization to the mesh's interior surface shell.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numba import njit, prange
from scipy.ndimage import distance_transform_edt
import trimesh


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = ROOT / "Render/test/fall-guys-trice-skin/trice_scene.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "initial_occupancy.npz"


@dataclass(frozen=True)
class MeshSetup:
    center_world: np.ndarray
    basis_world_from_voxel: np.ndarray
    vertices_local_scene: np.ndarray
    faces_local_scene: np.ndarray
    extent_scene_xyz: np.ndarray
    cylinder_source_axis: int


@dataclass(frozen=True)
class Geometry:
    center_world: np.ndarray
    basis_world_from_voxel: np.ndarray
    mesh_vertices_local_scene: np.ndarray
    faces_local_scene: np.ndarray
    extent_scene_xyz: np.ndarray
    mesh_extent_mm_xyz: np.ndarray
    extent_mm_xyz: np.ndarray
    shape_zyx: tuple[int, int, int]
    voxel_pitch_mm_xyz: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-config", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bbox-longest-edge-cm", type=float, default=5.0)
    parser.add_argument("--xy-dpi", type=float, default=300.0)
    parser.add_argument("--layer-thickness-um", type=float, default=14.0)
    parser.add_argument(
        "--active-shell-depth-mm",
        type=float,
        default=None,
        help=(
            "Restrict active voxels to this interior surface depth in mm; "
            "when omitted, all occupied voxels are active"
        ),
    )
    parser.add_argument("--occupancy-min", type=float, default=0.0)
    parser.add_argument("--occupancy-max", type=float, default=1.0)
    args = parser.parse_args()
    for name in (
        "bbox_longest_edge_cm", "xy_dpi", "layer_thickness_um",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.active_shell_depth_mm is not None and args.active_shell_depth_mm <= 0:
        parser.error("--active-shell-depth-mm must be positive")
    if not 0.0 <= args.occupancy_min < args.occupancy_max <= 1.0:
        parser.error("occupancy bounds must satisfy 0 <= min < max <= 1")
    return args


def require_dict(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def vector(value: object, label: str) -> np.ndarray:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f"{label} must contain three numbers")
    result = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must contain finite numbers")
    return result


def resolve_asset(config_path: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty path")
    path = Path(value)
    path = path if path.is_absolute() else config_path.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def read_obj_vertices(path: Path) -> np.ndarray:
    vertices = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.startswith("v "):
                fields = line.split()
                if len(fields) < 4:
                    raise ValueError(f"{path}:{line_number}: invalid vertex")
                vertices.append(tuple(float(value) for value in fields[1:4]))
    points = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.all(np.isfinite(points)):
        raise ValueError(f"{path} contains no valid finite vertices")
    return points


def read_obj_faces(path: Path, vertex_count: int) -> np.ndarray:
    """Read OBJ faces as 0-based triangles, fan-triangulating quads.

    Face records may carry texture/normal indices (``f v/t/n ...``); only the
    position index is used. Only triangles and quads are supported.
    """
    triangles: list[tuple[int, int, int]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.startswith("f "):
                continue
            fields = line.split()
            indices: list[int] = []
            for token in fields[1:]:
                position = token.split("/", 1)[0]
                index = int(position)
                if index == 0:
                    raise ValueError(
                        f"{path}:{line_number}: relative face indices are unsupported"
                    )
                if index < 0:
                    index += vertex_count + 1
                indices.append(index)
            if len(indices) < 3:
                raise ValueError(f"{path}:{line_number}: face needs at least three vertices")
            if len(indices) > 4:
                raise ValueError(
                    f"{path}:{line_number}: only triangular and quad faces are supported"
                )
            if len(indices) == 3:
                triangles.append((indices[0] - 1, indices[1] - 1, indices[2] - 1))
            else:
                triangles.append((indices[0] - 1, indices[1] - 1, indices[2] - 1))
                triangles.append((indices[0] - 1, indices[2] - 1, indices[3] - 1))
    if not triangles:
        raise ValueError(f"{path} contains no faces")
    faces = np.asarray(triangles, dtype=np.int64)
    if np.any((faces < 0) | (faces >= vertex_count)):
        raise ValueError(f"{path} contains a face referencing a missing vertex")
    return faces


def read_glb_geometry(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read all transformed glTF primitives into one indexed triangle mesh."""
    scene = trimesh.load(path, force="scene")
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    vertex_offset = 0
    for primitive in scene.dump(concatenate=False):
        primitive_vertices = np.asarray(primitive.vertices, dtype=np.float64)
        primitive_faces = np.asarray(primitive.faces, dtype=np.int64)
        if primitive_vertices.ndim != 2 or primitive_vertices.shape[1:] != (3,):
            raise ValueError(f"{path} contains an invalid mesh primitive")
        if primitive_faces.ndim != 2 or primitive_faces.shape[1:] != (3,):
            raise ValueError(f"{path} contains a non-triangular mesh primitive")
        vertices.append(primitive_vertices)
        faces.append(primitive_faces + vertex_offset)
        vertex_offset += len(primitive_vertices)
    if not vertices:
        raise ValueError(f"{path} contains no mesh primitives")
    source = np.ascontiguousarray(np.concatenate(vertices))
    triangles = np.ascontiguousarray(np.concatenate(faces))
    if not np.all(np.isfinite(source)):
        raise ValueError(f"{path} contains non-finite vertices")
    return source, triangles


def rotation_matrix_xyz(degrees_xyz: np.ndarray) -> np.ndarray:
    rx, ry, rz = np.radians(degrees_xyz)
    sx, cx, sy, cy, sz, cz = (
        math.sin(rx), math.cos(rx), math.sin(ry), math.cos(ry),
        math.sin(rz), math.cos(rz),
    )
    x = np.asarray([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    y = np.asarray([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    z = np.asarray([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return z @ y @ x


def load_mesh_setup(path: Path) -> MeshSetup:
    config = require_dict(json.loads(path.read_text(encoding="utf-8")), "scene configuration")
    if config.get("schema_version") != 1:
        raise ValueError("scene schema_version must be 1")
    mesh = require_dict(config.get("mesh"), "mesh")
    if mesh.get("glb") is not None:
        source_path = resolve_asset(path, mesh.get("glb"), "mesh.glb")
        source, faces = read_glb_geometry(source_path)
    else:
        source_path = resolve_asset(path, mesh.get("obj"), "mesh.obj")
        source = read_obj_vertices(source_path)
        faces = read_obj_faces(source_path, len(source))
    source_min, source_max = source.min(axis=0), source.max(axis=0)
    source_extent = source_max - source_min
    if np.any(source_extent <= 0):
        raise ValueError("mesh has a degenerate bounding box")
    cylinder_axis = int(np.argmin(source_extent))
    axis_order = [axis for axis in range(3) if axis != cylinder_axis] + [cylinder_axis]
    requested_extent = float(mesh.get("longest_extent"))
    if not math.isfinite(requested_extent) or requested_extent <= 0:
        raise ValueError("mesh.longest_extent must be positive")
    scale = requested_extent / float(source_extent.max())
    vertices = (source - 0.5 * (source_min + source_max))[:, axis_order] * scale
    basis = rotation_matrix_xyz(
        vector(mesh.get("rotation_degrees_xyz"), "mesh.rotation_degrees_xyz")
    )[:, axis_order].copy()
    if np.linalg.det(basis) < 0:
        basis[:, 2] *= -1.0
        vertices[:, 2] *= -1.0
    return MeshSetup(
        center_world=vector(mesh.get("center"), "mesh.center"),
        basis_world_from_voxel=basis,
        vertices_local_scene=vertices,
        faces_local_scene=np.ascontiguousarray(faces),
        extent_scene_xyz=np.ptp(vertices, axis=0),
        cylinder_source_axis=cylinder_axis,
    )


def make_geometry(mesh: MeshSetup, longest_cm: float, dpi: float, layer_um: float) -> Geometry:
    mm_per_scene_unit = longest_cm * 10.0 / float(mesh.extent_scene_xyz.max())
    mesh_extent_mm = mesh.extent_scene_xyz * mm_per_scene_unit
    pitch_mm = np.asarray([25.4 / dpi, 25.4 / dpi, layer_um / 1000.0])
    shape_xyz = np.maximum(1, np.ceil(mesh_extent_mm / pitch_mm - 1e-12).astype(np.int64))
    extent_mm = shape_xyz * pitch_mm
    return Geometry(
        center_world=mesh.center_world,
        basis_world_from_voxel=mesh.basis_world_from_voxel,
        mesh_vertices_local_scene=mesh.vertices_local_scene,
        faces_local_scene=mesh.faces_local_scene,
        extent_scene_xyz=extent_mm / mm_per_scene_unit,
        mesh_extent_mm_xyz=mesh_extent_mm,
        extent_mm_xyz=extent_mm,
        shape_zyx=tuple(int(value) for value in shape_xyz[::-1]),
        voxel_pitch_mm_xyz=pitch_mm,
    )


def point_in_triangle_2d(
    xx: np.ndarray,
    yy: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    tolerance: float = 1e-9,
) -> np.ndarray:
    """Barycentric point-in-triangle test for points (xx, yy) vs triangle a,b,c."""
    v0 = b - a
    v1 = c - a
    points = np.stack([xx - a[0], yy - a[1]], axis=-1)
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    denominator = d00 * d11 - d01 * d01
    if denominator <= 0.0:
        # Degenerate XY projection: a vertical ray cannot exit through it.
        return np.zeros(np.broadcast(xx, yy).shape, dtype=bool)
    d20 = points @ v0
    d21 = points @ v1
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    u = 1.0 - v - w
    return (v >= -tolerance) & (w >= -tolerance) & (u >= -tolerance)


@njit(parallel=True)
def _count_triangle_crossings(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    normal: np.ndarray,
    extent_scene: np.ndarray,
    pitch_scene: np.ndarray,
    nx: int,
    ny: int,
    counts: np.ndarray,
) -> None:
    """Count covered voxel columns for each triangle (parallel Numba pass)."""
    tolerance = 1e-9
    for triangle in prange(p0.shape[0]):
        ax, ay = p0[triangle, 0], p0[triangle, 1]
        bx, by = p1[triangle, 0], p1[triangle, 1]
        cx, cy = p2[triangle, 0], p2[triangle, 1]
        v0x, v0y = bx - ax, by - ay
        v1x, v1y = cx - ax, cy - ay
        d00 = v0x * v0x + v0y * v0y
        d01 = v0x * v1x + v0y * v1y
        d11 = v1x * v1x + v1y * v1y
        denominator = d00 * d11 - d01 * d01
        if abs(normal[triangle, 2]) <= 1e-12 or denominator <= 0.0:
            counts[triangle] = 0
            continue
        min_x = min(ax, min(bx, cx))
        max_x = max(ax, max(bx, cx))
        min_y = min(ay, min(by, cy))
        max_y = max(ay, max(by, cy))
        ix0 = max(0, int(math.floor((min_x + 0.5 * extent_scene[0]) / pitch_scene[0])))
        ix1 = min(nx - 1, int(math.floor((max_x + 0.5 * extent_scene[0]) / pitch_scene[0])))
        iy0 = max(0, int(math.floor((min_y + 0.5 * extent_scene[1]) / pitch_scene[1])))
        iy1 = min(ny - 1, int(math.floor((max_y + 0.5 * extent_scene[1]) / pitch_scene[1])))
        if ix1 < ix0 or iy1 < iy0:
            counts[triangle] = 0
            continue
        total = 0
        for iy in range(iy0, iy1 + 1):
            yy = -0.5 * extent_scene[1] + (iy + 0.5) * pitch_scene[1]
            for ix in range(ix0, ix1 + 1):
                xx = -0.5 * extent_scene[0] + (ix + 0.5) * pitch_scene[0]
                d20 = (xx - ax) * v0x + (yy - ay) * v0y
                d21 = (xx - ax) * v1x + (yy - ay) * v1y
                v = (d11 * d20 - d01 * d21) / denominator
                w = (d00 * d21 - d01 * d20) / denominator
                u = 1.0 - v - w
                if v >= -tolerance and w >= -tolerance and u >= -tolerance:
                    total += 1
        counts[triangle] = total


@njit(parallel=True)
def _write_triangle_crossings(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    normal: np.ndarray,
    plane_d: np.ndarray,
    extent_scene: np.ndarray,
    pitch_scene: np.ndarray,
    nx: int,
    ny: int,
    offsets: np.ndarray,
    columns: np.ndarray,
    crossings: np.ndarray,
) -> None:
    """Write triangle crossing events into disjoint preallocated ranges."""
    tolerance = 1e-9
    for triangle in prange(p0.shape[0]):
        if abs(normal[triangle, 2]) <= 1e-12:
            continue
        ax, ay = p0[triangle, 0], p0[triangle, 1]
        bx, by = p1[triangle, 0], p1[triangle, 1]
        cx, cy = p2[triangle, 0], p2[triangle, 1]
        v0x, v0y = bx - ax, by - ay
        v1x, v1y = cx - ax, cy - ay
        d00 = v0x * v0x + v0y * v0y
        d01 = v0x * v1x + v0y * v1y
        d11 = v1x * v1x + v1y * v1y
        denominator = d00 * d11 - d01 * d01
        if denominator <= 0.0:
            continue
        min_x = min(ax, min(bx, cx))
        max_x = max(ax, max(bx, cx))
        min_y = min(ay, min(by, cy))
        max_y = max(ay, max(by, cy))
        ix0 = max(0, int(math.floor((min_x + 0.5 * extent_scene[0]) / pitch_scene[0])))
        ix1 = min(nx - 1, int(math.floor((max_x + 0.5 * extent_scene[0]) / pitch_scene[0])))
        iy0 = max(0, int(math.floor((min_y + 0.5 * extent_scene[1]) / pitch_scene[1])))
        iy1 = min(ny - 1, int(math.floor((max_y + 0.5 * extent_scene[1]) / pitch_scene[1])))
        write = offsets[triangle]
        for iy in range(iy0, iy1 + 1):
            yy = -0.5 * extent_scene[1] + (iy + 0.5) * pitch_scene[1]
            for ix in range(ix0, ix1 + 1):
                xx = -0.5 * extent_scene[0] + (ix + 0.5) * pitch_scene[0]
                d20 = (xx - ax) * v0x + (yy - ay) * v0y
                d21 = (xx - ax) * v1x + (yy - ay) * v1y
                v = (d11 * d20 - d01 * d21) / denominator
                w = (d00 * d21 - d01 * d20) / denominator
                if v >= -tolerance and w >= -tolerance and 1.0 - v - w >= -tolerance:
                    columns[write] = iy * nx + ix
                    crossings[write] = (
                        plane_d[triangle] - normal[triangle, 0] * xx
                        - normal[triangle, 1] * yy
                    ) / normal[triangle, 2]
                    write += 1


def watertight_inside_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    extent_scene: np.ndarray,
    shape_xyz: tuple[int, int, int],
    pitch_scene: np.ndarray,
) -> np.ndarray:
    """Interior mask by even-odd ray casting along +Z against the triangle mesh.

    Returns a boolean array shaped ``(nz, ny, nx)`` marking voxels whose center
    is inside the watertight mesh. Crossings are collected per (x, y) column as
    the plane height at which a vertical ray pierces a triangle, then the parity
    is applied with a vectorized prefix XOR along Z.
    """
    nx, ny, nz = shape_xyz
    z_centers = -0.5 * extent_scene[2] + (np.arange(nz) + 0.5) * pitch_scene[2]

    p0 = vertices[faces[:, 0]]
    p1 = vertices[faces[:, 1]]
    p2 = vertices[faces[:, 2]]
    normal = np.cross(p1 - p0, p2 - p0)
    plane_d = np.einsum("ij,ij->i", normal, p0)

    # A vertical ray lies in the plane of triangles with a vanishing Z normal
    # component; such triangles cannot produce a crossing for this direction.
    valid = np.abs(normal[:, 2]) > 1e-12

    if not np.any(valid):
        raise ValueError("no mesh faces produce crossings along the voxel Z axis")

    counts = np.zeros(len(faces), dtype=np.int64)
    _count_triangle_crossings(
        p0, p1, p2, normal, extent_scene, pitch_scene, nx, ny, counts
    )
    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    event_count = int(offsets[-1])
    if event_count == 0:
        raise ValueError("no mesh faces cover voxel columns")
    columns = np.empty(event_count, dtype=np.int64)
    crossings = np.empty(event_count, dtype=np.float64)
    _write_triangle_crossings(
        p0, p1, p2, normal, plane_d, extent_scene, pitch_scene,
        nx, ny, offsets, columns, crossings
    )

    # The slice at which each crossing becomes active (first z-center >= crossing).
    slice_index = np.searchsorted(z_centers, crossings, side="left")
    keep = slice_index < nz
    slice_index = slice_index[keep]
    columns = columns[keep]
    flat_index = slice_index * (ny * nx) + columns

    toggles = np.zeros(nz * ny * nx, dtype=np.uint8)
    # XOR is exactly the parity operation required here and handles repeated
    # events at the same voxel index without sorting or a modulo pass.
    np.bitwise_xor.at(toggles, flat_index, 1)
    toggles = toggles.reshape(nz, ny, nx)
    # Prefix XOR along Z: a voxel is inside when an odd number of crossings
    # lies below its center.
    return np.logical_xor.accumulate(toggles, axis=0)


def initialize_occupancy(
    geometry: Geometry, minimum: float, maximum: float
) -> tuple[np.ndarray, dict[str, object]]:
    nz, ny, nx = geometry.shape_zyx
    pitch = geometry.extent_scene_xyz / np.asarray([nx, ny, nz])
    inside = watertight_inside_mask(
        geometry.mesh_vertices_local_scene,
        geometry.faces_local_scene,
        geometry.extent_scene_xyz,
        (nx, ny, nz),
        pitch,
    )
    occupancy = np.full(geometry.shape_zyx, minimum, dtype=np.float32)
    occupancy[inside] = maximum
    occupied = int(np.count_nonzero(occupancy == maximum))
    return occupancy, {
        "method": (
            "watertight mesh interior by even-odd ray casting along voxel Z; "
            "Numba-parallel two-pass triangle rasterization"
        ),
        "face_count": int(len(geometry.faces_local_scene)),
        "inside_voxels": occupied,
        "total_voxels": int(occupancy.size),
        "maximum_occupancy_fraction": float(occupied / occupancy.size),
    }


def make_surface_distance_mm(
    occupancy: np.ndarray,
    pitch_xyz: np.ndarray,
) -> np.ndarray:
    """Return each occupied voxel's distance to the exterior in millimeters.

    This uses the same anisotropic Euclidean distance transform as the active
    shell calculation. The array follows occupancy's ZYX layout. Exterior
    voxels are stored as zero; occupied boundary voxels have a positive distance
    measured from their center to the nearest exterior voxel center.
    """
    occupied = occupancy >= 0.5
    padded = np.pad(occupied, 1, mode="constant", constant_values=False)
    distance = distance_transform_edt(
        padded,
        sampling=tuple(pitch_xyz[::-1]),
    )[1:-1, 1:-1, 1:-1]
    distance = np.asarray(distance, dtype=np.float32, order="C")
    distance[~occupied] = 0.0
    return distance


def make_active_shell(occupancy: np.ndarray, pitch_xyz: np.ndarray, depth_mm: float) -> np.ndarray:
    occupied = occupancy >= 0.5
    distance = make_surface_distance_mm(occupancy, pitch_xyz)
    mask = occupied & (distance <= depth_mm)
    if not np.any(mask):
        raise ValueError("physical shell contains no active voxels")
    return np.ascontiguousarray(mask)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    scene_path = args.scene_config.resolve()
    mesh = load_mesh_setup(scene_path)
    geometry = make_geometry(mesh, args.bbox_longest_edge_cm, args.xy_dpi, args.layer_thickness_um)
    print("Building initial geometry occupancy ...", flush=True)
    occupancy, initialization = initialize_occupancy(
        geometry, args.occupancy_min, args.occupancy_max
    )
    occupied_mask = occupancy >= 0.5
    surface_distance_mm = make_surface_distance_mm(
        occupancy,
        geometry.voxel_pitch_mm_xyz,
    )
    if args.active_shell_depth_mm is None:
        active_mask = np.ascontiguousarray(occupied_mask)
        active_region = "all occupied voxels"
    else:
        active_mask = np.ascontiguousarray(
            occupied_mask & (surface_distance_mm <= args.active_shell_depth_mm)
        )
        active_region = "interior surface shell"
    if not np.any(active_mask):
        raise ValueError("mesh occupancy contains no active voxels")
    initialization.update({
        "scene_config": str(scene_path),
        "bbox_longest_edge_cm": args.bbox_longest_edge_cm,
        "xy_dpi": args.xy_dpi,
        "layer_thickness_um": args.layer_thickness_um,
        "active_region": active_region,
        "surface_distance_method": (
            "anisotropic Euclidean distance from occupied voxel center to "
            "nearest exterior voxel center; exterior values are zero"
        ),
        "surface_distance_units": "mm",
        "cylinder_source_axis": mesh.cylinder_source_axis,
    })
    if args.active_shell_depth_mm is not None:
        initialization["active_shell_depth_mm"] = args.active_shell_depth_mm
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        occupancy=occupancy,
        active_shell_mask=active_mask,
        surface_distance_mm=surface_distance_mm,
        shape_zyx=np.asarray(geometry.shape_zyx, dtype=np.int32),
        mesh_extent_scene_xyz=mesh.extent_scene_xyz.astype(np.float32),
        extent_scene_xyz=geometry.extent_scene_xyz.astype(np.float32),
        mesh_extent_mm_xyz=geometry.mesh_extent_mm_xyz.astype(np.float32),
        extent_mm_xyz=geometry.extent_mm_xyz.astype(np.float32),
        voxel_pitch_mm_xyz=geometry.voxel_pitch_mm_xyz.astype(np.float32),
        basis_world_from_voxel=geometry.basis_world_from_voxel.astype(np.float32),
        center_world=geometry.center_world.astype(np.float32),
        initialization_json=np.asarray(json.dumps(initialization, sort_keys=True, separators=(",", ":"))),
    )
    pitch_mm = geometry.voxel_pitch_mm_xyz
    extent_mm = geometry.extent_mm_xyz
    mesh_extent_mm = geometry.mesh_extent_mm_xyz
    occupied = int(np.count_nonzero(occupancy >= 0.5))
    active = int(np.count_nonzero(active_mask))
    print(
        f"Done in {time.perf_counter() - started:.2f}s: {output}\n"
        f"voxel ZYX={geometry.shape_zyx}; active voxels="
        f"{active}/{occupied}\n"
        f"pitch X/Y/Z (mm)="
        f"{pitch_mm[0]:.4f}/{pitch_mm[1]:.4f}/{pitch_mm[2]:.4f}\n"
        f"grid extent X/Y/Z (mm)="
        f"{extent_mm[0]:.3f}/{extent_mm[1]:.3f}/{extent_mm[2]:.3f} "
        f"= ({extent_mm[0] / 10:.3f}/{extent_mm[1] / 10:.3f}/{extent_mm[2] / 10:.3f} cm)\n"
        f"mesh extent X/Y/Z (mm)="
        f"{mesh_extent_mm[0]:.3f}/{mesh_extent_mm[1]:.3f}/{mesh_extent_mm[2]:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
