#!/usr/bin/env python3
"""Build print-resolution occupancy by carving voxels with silhouette masks.

Unlike build_mesh_occupancy.py, this visual-hull method never asks whether a
surface representation is watertight. It supports normalized mesh and Gaussian
Splatting scenes and retains voxels accepted by a configurable fraction of the
supplied silhouettes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import binary_dilation


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Render.test.build_mesh_occupancy import (  # noqa: E402
    MeshSetup,
    load_mesh_setup,
    make_active_shell,
    make_geometry,
    rotation_matrix_xyz,
)
from utility.gaussian_splatting import read_graphdeco_ply  # noqa: E402


@dataclass(frozen=True)
class ViewMask:
    name: str
    scene_config: Path
    mask_path: Path
    mask: np.ndarray
    camera_position: np.ndarray
    camera_target: np.ndarray
    camera_up: np.ndarray
    fov_degrees: float
    fov_axis: str


@dataclass(frozen=True)
class Projection:
    name: str
    mask: np.ndarray
    right_coeff: np.ndarray
    up_coeff: np.ndarray
    depth_coeff: np.ndarray
    right_offset: float
    up_offset: float
    depth_offset: float
    tan_half_fov_x: float
    tan_half_fov_y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-config",
        type=Path,
        required=True,
        help="Base normalized-mesh or normalized-gaussians scene.",
    )
    parser.add_argument(
        "--mesh-view-dir",
        "--view-dir",
        dest="view_dir",
        type=Path,
        required=True,
        help="render output containing view_*/scene_config.json and mask.npz",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bbox-longest-edge-cm", type=float, default=5.0)
    parser.add_argument("--xy-dpi", type=float, default=300.0)
    parser.add_argument("--layer-thickness-um", type=float, default=14.0)
    parser.add_argument("--active-shell-depth-mm", type=float, default=0.8)
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.01,
        help="Minimum antialiased mask coverage treated as foreground.",
    )
    parser.add_argument(
        "--mask-dilation-pixels",
        type=int,
        default=1,
        help="Conservative 2D silhouette expansion applied before carving.",
    )
    parser.add_argument(
        "--required-view-fraction",
        type=float,
        default=1.0,
        help=(
            "Fraction of silhouettes that must contain a voxel projection; "
            "use less than 1 for noisy GS masks (default: 1)"
        ),
    )
    parser.add_argument(
        "--chunk-voxels",
        type=int,
        default=2_000_000,
        help="Approximate maximum voxel centers projected at once.",
    )
    parser.add_argument("--occupancy-min", type=float, default=0.0)
    parser.add_argument("--occupancy-max", type=float, default=1.0)
    args = parser.parse_args()

    positive = (
        "bbox_longest_edge_cm",
        "xy_dpi",
        "layer_thickness_um",
        "active_shell_depth_mm",
        "chunk_voxels",
    )
    for name in positive:
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0.0 <= args.mask_threshold <= 1.0:
        parser.error("--mask-threshold must be in [0, 1]")
    if args.mask_dilation_pixels < 0:
        parser.error("--mask-dilation-pixels must be non-negative")
    if not 0.0 < args.required_view_fraction <= 1.0:
        parser.error("--required-view-fraction must be in (0, 1]")
    if not 0.0 <= args.occupancy_min < args.occupancy_max <= 1.0:
        parser.error("occupancy bounds must satisfy 0 <= min < max <= 1")
    return args


def require_dict(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def vector3(value: object, label: str) -> np.ndarray:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 3
    ):
        raise ValueError(f"{label} must contain three numbers")
    result = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must contain finite numbers")
    return result


def normalized(value: np.ndarray, label: str) -> np.ndarray:
    length = float(np.linalg.norm(value))
    if length <= 1e-12:
        raise ValueError(f"{label} must be non-zero")
    return value / length


def resolve_asset(config_path: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty path")
    path = Path(value)
    return (path if path.is_absolute() else config_path.parent / path).resolve()


def scene_signature(path: Path) -> tuple[object, ...]:
    config = require_dict(
        json.loads(path.read_text(encoding="utf-8")), f"scene {path}"
    )
    if config.get("schema_version") != 1:
        raise ValueError(f"{path}: scene schema_version must be 1")
    coordinate_space = config.get("coordinate_space")
    if coordinate_space == "normalized_mesh":
        asset_config = require_dict(config.get("mesh"), f"mesh in {path}")
        kind = "glb" if asset_config.get("glb") is not None else "obj"
        asset = resolve_asset(path, asset_config.get(kind), f"mesh.{kind}")
        label = "mesh"
    elif coordinate_space == "normalized_gaussians":
        asset_config = require_dict(
            config.get("gaussians"), f"gaussians in {path}"
        )
        kind = "gaussian_ply"
        asset = resolve_asset(path, asset_config.get("ply"), "gaussians.ply")
        label = "gaussians"
    else:
        raise ValueError(
            f"{path}: unsupported coordinate_space {coordinate_space!r}"
        )
    return (
        kind,
        asset,
        tuple(vector3(asset_config.get("center"), f"{label}.center")),
        tuple(
            vector3(
                asset_config.get("rotation_degrees_xyz"),
                f"{label}.rotation_degrees_xyz",
            )
        ),
        float(asset_config.get("longest_extent")),
    )


def load_asset_setup(path: Path) -> tuple[MeshSetup, str]:
    config = require_dict(
        json.loads(path.read_text(encoding="utf-8")), "scene configuration"
    )
    coordinate_space = config.get("coordinate_space")
    if coordinate_space == "normalized_mesh":
        return load_mesh_setup(path), "mesh"
    if coordinate_space != "normalized_gaussians":
        raise ValueError(
            "scene coordinate_space must be 'normalized_mesh' or "
            "'normalized_gaussians'"
        )
    gaussian_config = require_dict(config.get("gaussians"), "gaussians")
    ply_path = resolve_asset(path, gaussian_config.get("ply"), "gaussians.ply")
    cloud = read_graphdeco_ply(ply_path)
    source_min = cloud.means.min(axis=0).astype(np.float64)
    source_max = cloud.means.max(axis=0).astype(np.float64)
    source_extent = source_max - source_min
    if np.any(source_extent <= 0.0):
        raise ValueError("Gaussian means have a degenerate bounding box")
    requested_extent = float(gaussian_config.get("longest_extent"))
    if not math.isfinite(requested_extent) or requested_extent <= 0.0:
        raise ValueError("gaussians.longest_extent must be positive")
    scale = requested_extent / float(source_extent.max())
    means_local = (
        cloud.means.astype(np.float64) - 0.5 * (source_min + source_max)
    ) * scale
    basis = rotation_matrix_xyz(
        vector3(
            gaussian_config.get("rotation_degrees_xyz"),
            "gaussians.rotation_degrees_xyz",
        )
    )
    return (
        MeshSetup(
            center_world=vector3(gaussian_config.get("center"), "gaussians.center"),
            basis_world_from_voxel=np.ascontiguousarray(basis),
            vertices_local_scene=np.ascontiguousarray(means_local),
            faces_local_scene=np.empty((0, 3), dtype=np.int64),
            extent_scene_xyz=np.ptp(means_local, axis=0),
            cylinder_source_axis=int(np.argmin(source_extent)),
        ),
        "gaussian_splatting",
    )


def load_view_masks(
    root: Path,
    base_signature: tuple[object, ...],
    threshold: float,
    dilation_pixels: int,
) -> list[ViewMask]:
    directories = sorted(path for path in root.glob("view_*") if path.is_dir())
    if not directories:
        raise FileNotFoundError(f"{root} has no view_* directories")
    views: list[ViewMask] = []
    for directory in directories:
        scene_path = directory / "scene_config.json"
        mask_path = directory / "mask.npz"
        if not scene_path.is_file():
            raise FileNotFoundError(f"missing view scene configuration: {scene_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(
                f"missing silhouette {mask_path}; rerun render_mesh.py"
            )
        if scene_signature(scene_path) != base_signature:
            raise ValueError(
                f"{scene_path}: asset normalization differs from --scene-config"
            )
        config = require_dict(
            json.loads(scene_path.read_text(encoding="utf-8")),
            f"scene {scene_path}",
        )
        camera = require_dict(config.get("camera"), f"camera in {scene_path}")
        coordinate_space = config.get("coordinate_space")
        fov_axis = "y" if coordinate_space == "normalized_gaussians" else "x"
        with np.load(mask_path, allow_pickle=False) as archive:
            if "coverage" not in archive:
                raise ValueError(f"{mask_path} has no coverage array")
            coverage = np.asarray(archive["coverage"], dtype=np.float32)
        if (
            coverage.ndim != 2
            or not np.all(np.isfinite(coverage))
            or np.any((coverage < 0.0) | (coverage > 1.0))
        ):
            raise ValueError(f"{mask_path} must contain a finite HxW coverage mask")
        mask = coverage >= threshold
        if dilation_pixels:
            mask = binary_dilation(mask, iterations=dilation_pixels)
        if not np.any(mask):
            raise ValueError(f"{mask_path} contains no foreground pixels")
        fov = float(camera.get("fov_degrees"))
        if not math.isfinite(fov) or not 1.0 <= fov < 179.0:
            raise ValueError(f"{scene_path}: camera FOV must be in [1, 179)")
        views.append(
            ViewMask(
                name=directory.name,
                scene_config=scene_path.resolve(),
                mask_path=mask_path.resolve(),
                mask=np.ascontiguousarray(mask),
                camera_position=vector3(camera.get("position"), "camera.position"),
                camera_target=vector3(camera.get("target"), "camera.target"),
                camera_up=vector3(camera.get("up"), "camera.up"),
                fov_degrees=fov,
                fov_axis=fov_axis,
            )
        )
    return views


def make_projection(
    view: ViewMask,
    center_world: np.ndarray,
    basis_world_from_voxel: np.ndarray,
) -> Projection:
    forward = normalized(
        view.camera_target - view.camera_position,
        f"{view.name} camera view direction",
    )
    right = normalized(
        np.cross(forward, view.camera_up),
        f"{view.name} camera right direction",
    )
    camera_up = normalized(
        np.cross(right, forward),
        f"{view.name} camera corrected up direction",
    )
    center_from_camera = center_world - view.camera_position
    height, width = view.mask.shape
    tan_half_fov = math.tan(math.radians(view.fov_degrees) * 0.5)
    if view.fov_axis == "y":
        # gsplat scene configs use vertical FOV and square pixels.
        tan_half_fov_y = tan_half_fov
        tan_half_fov_x = tan_half_fov_y * width / height
    else:
        # render_mesh.py leaves Mitsuba's perspective fov_axis at default X.
        tan_half_fov_x = tan_half_fov
        tan_half_fov_y = tan_half_fov_x * height / width
    return Projection(
        name=view.name,
        mask=view.mask,
        right_coeff=np.asarray(basis_world_from_voxel.T @ right, dtype=np.float32),
        up_coeff=np.asarray(basis_world_from_voxel.T @ camera_up, dtype=np.float32),
        depth_coeff=np.asarray(
            basis_world_from_voxel.T @ forward, dtype=np.float32
        ),
        right_offset=float(np.dot(center_from_camera, right)),
        up_offset=float(np.dot(center_from_camera, camera_up)),
        depth_offset=float(np.dot(center_from_camera, forward)),
        tan_half_fov_x=tan_half_fov_x,
        tan_half_fov_y=tan_half_fov_y,
    )


def carve_slab(
    local_x: np.ndarray,
    local_y: np.ndarray,
    local_z: np.ndarray,
    projections: list[Projection],
    required_view_fraction: float,
) -> np.ndarray:
    shape = (len(local_z), len(local_y), len(local_x))
    required_votes = max(
        1, math.ceil(required_view_fraction * len(projections) - 1e-12)
    )
    votes = np.zeros(math.prod(shape), dtype=np.uint16)
    possible = np.ones(math.prod(shape), dtype=bool)
    x = local_x[np.newaxis, np.newaxis, :]
    y = local_y[np.newaxis, :, np.newaxis]
    z = local_z[:, np.newaxis, np.newaxis]
    for view_index, projection in enumerate(projections):
        depth = (
            projection.depth_offset
            + projection.depth_coeff[0] * x
            + projection.depth_coeff[1] * y
            + projection.depth_coeff[2] * z
        )
        candidates = np.flatnonzero(possible & (depth.ravel() > 1e-8))
        if candidates.size:
            horizontal = (
                projection.right_offset
                + projection.right_coeff[0] * x
                + projection.right_coeff[1] * y
                + projection.right_coeff[2] * z
            ).ravel()[candidates]
            vertical = (
                projection.up_offset
                + projection.up_coeff[0] * x
                + projection.up_coeff[1] * y
                + projection.up_coeff[2] * z
            ).ravel()[candidates]
            candidate_depth = depth.ravel()[candidates]
            normalized_x = horizontal / (
                candidate_depth * projection.tan_half_fov_x
            )
            normalized_y = vertical / (
                candidate_depth * projection.tan_half_fov_y
            )
            inside = (
                (normalized_x >= -1.0)
                & (normalized_x < 1.0)
                & (normalized_y > -1.0)
                & (normalized_y <= 1.0)
            )
            visible_candidates = candidates[inside]
            if visible_candidates.size:
                height, width = projection.mask.shape
                pixel_x = np.floor(
                    0.5 * (normalized_x[inside] + 1.0) * width
                ).astype(np.int64)
                pixel_y = np.floor(
                    0.5 * (1.0 - normalized_y[inside]) * height
                ).astype(np.int64)
                pixel_x = np.clip(pixel_x, 0, width - 1)
                pixel_y = np.clip(pixel_y, 0, height - 1)
                accepted = projection.mask[pixel_y, pixel_x]
                votes[visible_candidates[accepted]] += 1
        remaining_views = len(projections) - view_index - 1
        possible &= votes + remaining_views >= required_votes
        if not np.any(possible):
            break
    return (votes >= required_votes).reshape(shape)


def visual_hull_mask(
    geometry,
    views: list[ViewMask],
    chunk_voxels: int,
    required_view_fraction: float,
) -> np.ndarray:
    nz, ny, nx = geometry.shape_zyx
    local_extent = np.asarray(geometry.extent_scene_xyz, dtype=np.float32)
    local_x = -0.5 * local_extent[0] + (
        np.arange(nx, dtype=np.float32) + 0.5
    ) * (local_extent[0] / nx)
    local_y = -0.5 * local_extent[1] + (
        np.arange(ny, dtype=np.float32) + 0.5
    ) * (local_extent[1] / ny)
    local_z_all = -0.5 * local_extent[2] + (
        np.arange(nz, dtype=np.float32) + 0.5
    ) * (local_extent[2] / nz)
    projections = [
        make_projection(
            view,
            geometry.center_world,
            geometry.basis_world_from_voxel,
        )
        for view in views
    ]
    slices_per_chunk = max(1, chunk_voxels // (ny * nx))
    hull = np.empty((nz, ny, nx), dtype=bool)
    for start in range(0, nz, slices_per_chunk):
        end = min(nz, start + slices_per_chunk)
        hull[start:end] = carve_slab(
            local_x,
            local_y,
            local_z_all[start:end],
            projections,
            required_view_fraction,
        )
        retained = int(np.count_nonzero(hull[start:end]))
        print(
            f"Visual hull slices {start}:{end}/{nz}; retained {retained} voxels",
            flush=True,
        )
    return hull


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    scene_path = args.scene_config.resolve()
    asset, asset_type = load_asset_setup(scene_path)
    geometry = make_geometry(
        asset,
        args.bbox_longest_edge_cm,
        args.xy_dpi,
        args.layer_thickness_um,
    )
    views = load_view_masks(
        args.view_dir.resolve(),
        scene_signature(scene_path),
        args.mask_threshold,
        args.mask_dilation_pixels,
    )
    print(
        f"Building visual hull from {len(views)} silhouettes; "
        f"voxel ZYX={geometry.shape_zyx}",
        flush=True,
    )
    hull = visual_hull_mask(
        geometry,
        views,
        args.chunk_voxels,
        args.required_view_fraction,
    )
    occupancy = np.full(geometry.shape_zyx, args.occupancy_min, dtype=np.float32)
    occupancy[hull] = args.occupancy_max
    del hull
    active_shell = make_active_shell(
        occupancy,
        geometry.voxel_pitch_mm_xyz,
        args.active_shell_depth_mm,
    )
    occupied = int(np.count_nonzero(occupancy >= 0.5))
    optimized = int(np.count_nonzero(active_shell))
    initialization = {
        "method": (
            "visual hull: intersection of perspective back-projected "
            "antialiased silhouettes at voxel centers with a configurable "
            "view-consensus fraction"
        ),
        "scene_config": str(scene_path),
        "view_dir": str(args.view_dir.resolve()),
        "asset_type": asset_type,
        "view_count": len(views),
        "views": [
            {
                "name": view.name,
                "scene_config": str(view.scene_config),
                "mask_npz": str(view.mask_path),
                "mask_resolution_hw": list(view.mask.shape),
            }
            for view in views
        ],
        "bbox_longest_edge_cm": args.bbox_longest_edge_cm,
        "xy_dpi": args.xy_dpi,
        "layer_thickness_um": args.layer_thickness_um,
        "active_shell_depth_mm": args.active_shell_depth_mm,
        "mask_threshold": args.mask_threshold,
        "mask_dilation_pixels": args.mask_dilation_pixels,
        "required_view_fraction": args.required_view_fraction,
        "required_view_count": math.ceil(
            args.required_view_fraction * len(views) - 1e-12
        ),
        "cylinder_source_axis": asset.cylinder_source_axis,
        "inside_voxels": occupied,
        "total_voxels": int(occupancy.size),
        "maximum_occupancy_fraction": float(occupied / occupancy.size),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        occupancy=occupancy,
        active_shell_mask=np.ascontiguousarray(active_shell),
        shape_zyx=np.asarray(geometry.shape_zyx, dtype=np.int32),
        mesh_extent_scene_xyz=asset.extent_scene_xyz.astype(np.float32),
        extent_scene_xyz=geometry.extent_scene_xyz.astype(np.float32),
        mesh_extent_mm_xyz=geometry.mesh_extent_mm_xyz.astype(np.float32),
        extent_mm_xyz=geometry.extent_mm_xyz.astype(np.float32),
        voxel_pitch_mm_xyz=geometry.voxel_pitch_mm_xyz.astype(np.float32),
        basis_world_from_voxel=geometry.basis_world_from_voxel.astype(np.float32),
        center_world=geometry.center_world.astype(np.float32),
        initialization_json=np.asarray(
            json.dumps(initialization, sort_keys=True, separators=(",", ":"))
        ),
    )
    pitch = geometry.voxel_pitch_mm_xyz
    extent = geometry.extent_mm_xyz
    print(
        f"Done in {time.perf_counter() - started:.2f}s: {output}\n"
        f"voxel ZYX={geometry.shape_zyx}; active shell="
        f"{optimized}/{occupied}; views={len(views)}\n"
        f"pitch X/Y/Z (mm)={pitch[0]:.4f}/{pitch[1]:.4f}/{pitch[2]:.4f}\n"
        f"grid extent X/Y/Z (mm)="
        f"{extent[0]:.3f}/{extent[1]:.3f}/{extent[2]:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
