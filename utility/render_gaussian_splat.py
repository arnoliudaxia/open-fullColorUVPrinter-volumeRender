#!/usr/bin/env python3
"""Render a Graphdeco-style 3D Gaussian Splatting PLY with gsplat."""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

try:
    from utility.gaussian_splatting import (
        fibonacci_sphere_camera,
        look_at_view_matrix,
        normalization_from_means,
        perspective_intrinsics,
        read_graphdeco_ply,
    )
except ModuleNotFoundError:  # Allow direct execution from utility/.
    from gaussian_splatting import (  # type: ignore[no-redef]
        fibonacci_sphere_camera,
        look_at_view_matrix,
        normalization_from_means,
        perspective_intrinsics,
        read_graphdeco_ply,
    )


SCHEMA_VERSION = 1
COORDINATE_SPACE = "normalized_gaussians"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--sh-degree",
        type=int,
        help="maximum SH degree to evaluate (default: all coefficients in PLY)",
    )
    parser.add_argument("--near-plane", type=float, default=0.01)
    parser.add_argument("--far-plane", type=float, default=100.0)
    parser.add_argument(
        "--opacity-threshold",
        type=float,
        default=0.0,
        help="discard Gaussians below this activated opacity (default: 0)",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="alpha threshold used for mask.npz['binary'] (default: 0.5)",
    )
    parser.add_argument(
        "--radius-clip",
        type=float,
        default=0.0,
        help="discard projected Gaussians with radius at or below this many pixels",
    )
    parser.add_argument(
        "--antialiased",
        action="store_true",
        help="use gsplat's antialiased rasterization instead of classic mode",
    )
    parser.add_argument("--orbit-views", type=int, default=1)
    parser.add_argument("--sphere-views", type=int, default=1)
    parser.add_argument(
        "--view-batch-size",
        type=int,
        default=4,
        help="number of cameras passed to each gsplat call (default: 4)",
    )
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if args.orbit_views <= 0 or args.sphere_views <= 0:
        parser.error("--orbit-views and --sphere-views must be positive")
    if args.orbit_views > 1 and args.sphere_views > 1:
        parser.error("--orbit-views and --sphere-views cannot both exceed 1")
    if args.view_batch_size <= 0:
        parser.error("--view-batch-size must be positive")
    if not 0.0 <= args.opacity_threshold < 1.0:
        parser.error("--opacity-threshold must be in [0, 1)")
    if not 0.0 <= args.mask_threshold <= 1.0:
        parser.error("--mask-threshold must be in [0, 1]")
    if args.radius_clip < 0.0:
        parser.error("--radius-clip must be non-negative")
    if not 0.0 < args.near_plane < args.far_plane:
        parser.error("require 0 < --near-plane < --far-plane")
    if args.sh_degree is not None and not 0 <= args.sh_degree <= 3:
        parser.error("--sh-degree must be in [0, 3]")
    return args


def require_dict(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def vector3(value: object, label: str) -> tuple[float, float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be an array of three numbers")
    if len(value) != 3:
        raise ValueError(f"{label} must contain three numbers")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{label} must contain finite numbers")
    return result  # type: ignore[return-value]


def finite_float(value: object, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def load_scene_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError("scene config root must be an object")
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    if config.get("coordinate_space") != COORDINATE_SPACE:
        raise ValueError(f"coordinate_space must be {COORDINATE_SPACE!r}")

    gaussian_config = require_dict(config.get("gaussians"), "gaussians")
    if not isinstance(gaussian_config.get("ply"), str):
        raise ValueError("gaussians.ply must be a path string")
    center = vector3(gaussian_config.get("center"), "gaussians.center")
    rotation = vector3(
        gaussian_config.get("rotation_degrees_xyz", [0.0, 0.0, 0.0]),
        "gaussians.rotation_degrees_xyz",
    )
    if any(abs(angle) > 1e-9 for angle in rotation):
        raise ValueError(
            "non-zero Gaussian model rotation is not supported yet because its "
            "directional SH coefficients must be rotated consistently"
        )
    longest_extent = finite_float(
        gaussian_config.get("longest_extent"), "gaussians.longest_extent"
    )
    if longest_extent <= 0.0:
        raise ValueError("gaussians.longest_extent must be positive")

    camera = require_dict(config.get("camera"), "camera")
    position = vector3(camera.get("position"), "camera.position")
    target = vector3(camera.get("target"), "camera.target")
    up = vector3(camera.get("up"), "camera.up")
    fov = finite_float(camera.get("fov_degrees"), "camera.fov_degrees")
    look_at_view_matrix(position, target, up)
    perspective_intrinsics(1, 1, fov)

    background = require_dict(config.get("background"), "background")
    background_rgb = vector3(background.get("rgb"), "background.rgb")
    if any(value < 0.0 or value > 1.0 for value in background_rgb):
        raise ValueError("background.rgb values must be in [0, 1]")
    environment = require_dict(config.get("environment"), "environment")
    if environment.get("type") != "constant":
        raise ValueError("environment.type must be 'constant'")
    environment_rgb = vector3(
        environment.get("radiance_rgb"), "environment.radiance_rgb"
    )
    environment_scale = finite_float(
        environment.get("scale"), "environment.scale"
    )
    if any(value < 0.0 for value in environment_rgb) or environment_scale <= 0.0:
        raise ValueError("environment radiance must be non-negative and scale positive")
    color_space = config.get("color_space", "srgb")
    if color_space not in ("srgb", "linear_srgb"):
        raise ValueError("color_space must be 'srgb' or 'linear_srgb'")

    # Store normalized values back so downstream metadata is unambiguous.
    gaussian_config["center"] = list(center)
    gaussian_config["rotation_degrees_xyz"] = list(rotation)
    gaussian_config["longest_extent"] = longest_extent
    camera["position"] = list(position)
    camera["target"] = list(target)
    camera["up"] = list(up)
    camera["fov_degrees"] = fov
    background["rgb"] = list(background_rgb)
    environment["radiance_rgb"] = list(environment_rgb)
    environment["scale"] = environment_scale
    config["color_space"] = color_space
    return config


def resolve_ply_path(config_path: Path, config: dict[str, Any]) -> Path:
    value = Path(require_dict(config["gaussians"], "gaussians")["ply"])
    if not value.is_absolute():
        value = config_path.parent / value
    path = value.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Gaussian PLY does not exist: {path}")
    return path


def reset_output_directory(
    path: Path,
    *,
    protected_files: Sequence[Path] = (),
) -> Path:
    """Remove an existing output tree and recreate it with safety checks."""

    unresolved = path.expanduser().absolute()
    if unresolved.is_symlink():
        raise ValueError(f"refusing to clear symlinked output directory: {unresolved}")
    output = unresolved.resolve()
    forbidden = {Path("/").resolve(), Path.cwd().resolve(), Path.home().resolve()}
    if output in forbidden:
        raise ValueError(f"refusing to clear unsafe output directory: {output}")
    for protected_file in protected_files:
        protected = protected_file.resolve()
        if output == protected or output in protected.parents:
            raise ValueError(
                f"refusing to clear {output}: it contains input file {protected}"
            )
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"output path exists but is not a directory: {output}")
        shutil.rmtree(output)
        print(f"Cleared output directory: {output}", flush=True)
    output.mkdir(parents=True)
    return output


def make_view_configs(config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    view_count = max(args.orbit_views, args.sphere_views)
    result: list[dict[str, Any]] = []
    for index in range(view_count):
        view_config = copy.deepcopy(config)
        camera = require_dict(view_config["camera"], "camera")
        position = np.asarray(camera["position"], dtype=np.float64)
        target = np.asarray(camera["target"], dtype=np.float64)
        if args.orbit_views > 1:
            offset = position - target
            angle = 2.0 * math.pi * index / view_count
            cosine, sine = math.cos(angle), math.sin(angle)
            camera["position"] = [
                float(target[0] + cosine * offset[0] - sine * offset[1]),
                float(target[1] + sine * offset[0] + cosine * offset[1]),
                float(target[2] + offset[2]),
            ]
        elif args.sphere_views > 1:
            radius = float(np.linalg.norm(position - target))
            sphere_position, sphere_up = fibonacci_sphere_camera(
                index, view_count, target, radius
            )
            camera["position"] = sphere_position.tolist()
            camera["up"] = sphere_up.tolist()
        result.append(view_config)
    return result


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(srgb), 0.0, 1.0)
    return np.where(
        values <= 0.04045,
        values / 12.92,
        np.power((values + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(linear), 0.0, None)
    return np.where(
        values <= 0.0031308,
        12.92 * values,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )


def write_view_outputs(
    output: Path,
    view_config: dict[str, Any],
    config_path: Path,
    ply_path: Path,
    rgb: np.ndarray,
    alpha: np.ndarray,
    args: argparse.Namespace,
    view_index: int,
    view_count: int,
    shared_metadata: dict[str, Any],
    elapsed_seconds: float,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    output_config = copy.deepcopy(view_config)
    require_dict(output_config["gaussians"], "gaussians")["ply"] = str(ply_path)
    scene_config_path = output / "scene_config.json"
    scene_config_path.write_text(
        json.dumps(output_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    raw_rgb = np.asarray(rgb, dtype=np.float32)
    coverage = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    if raw_rgb.shape != (args.height, args.width, 3):
        raise RuntimeError(f"gsplat returned invalid RGB shape {raw_rgb.shape}")
    if coverage.shape != (args.height, args.width):
        raise RuntimeError(f"gsplat returned invalid alpha shape {coverage.shape}")
    if not np.all(np.isfinite(raw_rgb)) or not np.all(np.isfinite(coverage)):
        raise RuntimeError("gsplat returned non-finite RGB or alpha values")

    color_space = view_config["color_space"]
    if color_space == "srgb":
        encoded_rgb = np.clip(raw_rgb, 0.0, 1.0)
        linear_rgb = srgb_to_linear(encoded_rgb)
    else:
        linear_rgb = np.clip(raw_rgb, 0.0, None)
        encoded_rgb = np.clip(linear_to_srgb(linear_rgb), 0.0, 1.0)
    linear_rgb = np.ascontiguousarray(linear_rgb.astype(np.float32))
    encoded_rgb = np.ascontiguousarray(encoded_rgb.astype(np.float32))

    rgb_png_path = output / "rgb.png"
    rgb_npz_path = output / "rgb.npz"
    mask_png_path = output / "mask.png"
    mask_npz_path = output / "mask.npz"
    Image.fromarray(
        np.rint(encoded_rgb * 255.0).astype(np.uint8), mode="RGB"
    ).save(rgb_png_path)
    np.savez_compressed(
        rgb_npz_path,
        linear_srgb=linear_rgb,
        srgb=encoded_rgb,
        gsplat_rgb=raw_rgb,
    )
    Image.fromarray(np.rint(coverage * 255.0).astype(np.uint8), mode="L").save(
        mask_png_path
    )
    np.savez_compressed(
        mask_npz_path,
        coverage=coverage,
        binary=coverage >= args.mask_threshold,
    )

    metadata = {
        "experiment": "Graphdeco PLY rendered with gsplat",
        "scene_config": str(config_path),
        "view_index": view_index,
        "view_count": view_count,
        "resolution": [args.width, args.height],
        "device": args.device,
        "near_plane": args.near_plane,
        "far_plane": args.far_plane,
        "radius_clip_pixels": args.radius_clip,
        "rasterize_mode": "antialiased" if args.antialiased else "classic",
        "mask_threshold": args.mask_threshold,
        "elapsed_seconds": elapsed_seconds,
        "camera": copy.deepcopy(view_config["camera"]),
        **shared_metadata,
        "outputs": {
            "scene_config": str(scene_config_path),
            "rgb_png": str(rgb_png_path),
            "rgb_npz": str(rgb_npz_path),
            "mask_png": str(mask_png_path),
            "mask_npz": str(mask_npz_path),
        },
    }
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    config_path = args.scene_config.resolve()
    config = load_scene_config(config_path)
    ply_path = resolve_ply_path(config_path, config)

    try:
        import torch
        from gsplat.rendering import rasterization
        import gsplat
    except ImportError as error:
        raise SystemExit(
            "The CUDA renderer requires torch and gsplat. Install the project "
            "CUDA extra first: uv sync --extra cuda"
        ) from error
    if not args.device.startswith("cuda"):
        raise SystemExit("gsplat requires a CUDA device such as --device cuda:0")
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot access CUDA on this machine")
    device = torch.device(args.device)

    started_loading = time.perf_counter()
    cloud = read_graphdeco_ply(ply_path)
    original_gaussian_count = cloud.count
    gaussian_config = require_dict(config["gaussians"], "gaussians")
    normalization = normalization_from_means(
        cloud.means,
        world_center=gaussian_config["center"],
        target_longest_extent=gaussian_config["longest_extent"],
    )
    opacities_numpy = cloud.opacities()
    if args.opacity_threshold > 0.0:
        selection = opacities_numpy >= args.opacity_threshold
        if not np.any(selection):
            raise ValueError("opacity threshold discarded every Gaussian")
        cloud = cloud.subset(selection)
        opacities_numpy = opacities_numpy[selection]

    sh_degree = cloud.sh_degree if args.sh_degree is None else args.sh_degree
    if sh_degree > cloud.sh_degree:
        raise ValueError(
            f"requested SH degree {sh_degree}, but PLY only contains degree "
            f"{cloud.sh_degree}"
        )
    coefficient_count = (sh_degree + 1) ** 2
    means_numpy = normalization.transform_means(cloud.means)
    scales_numpy = cloud.scales() * np.float32(normalization.uniform_scale)

    means = torch.from_numpy(means_numpy).to(device)
    quaternions = torch.from_numpy(cloud.quaternions).to(device)
    scales = torch.from_numpy(np.ascontiguousarray(scales_numpy)).to(device)
    opacities = torch.from_numpy(np.ascontiguousarray(opacities_numpy)).to(device)
    sh_coefficients = torch.from_numpy(
        np.ascontiguousarray(cloud.sh_coefficients[:, :coefficient_count])
    ).to(device)
    view_configs = make_view_configs(config, args)
    view_matrices = np.stack(
        [
            look_at_view_matrix(
                view["camera"]["position"],
                view["camera"]["target"],
                view["camera"]["up"],
            )
            for view in view_configs
        ]
    )
    intrinsics = np.stack(
        [
            perspective_intrinsics(
                args.width, args.height, view["camera"]["fov_degrees"]
            )
            for view in view_configs
        ]
    )
    background_numpy = np.asarray(config["background"]["rgb"], dtype=np.float32)
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - started_loading

    source_count = int(opacities_numpy.shape[0])
    shared_metadata = {
        "backend": "gsplat",
        "gsplat_version": getattr(gsplat, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "ply": str(ply_path),
        "source_gaussian_count": original_gaussian_count,
        "rendered_gaussian_count": source_count,
        "opacity_threshold": args.opacity_threshold,
        "sh_degree_in_ply": cloud.sh_degree,
        "sh_degree_rendered": sh_degree,
        "sh_layout": "N,K,RGB; Graphdeco channel-major f_rest decoded",
        "quaternion_convention": "normalized wxyz",
        "scale_activation": "exp(log_scale) times normalization uniform_scale",
        "opacity_activation": "sigmoid(opacity_logit)",
        "color_space": config["color_space"],
        "normalization": {
            "source_bounds_min": normalization.source_bounds_min.tolist(),
            "source_bounds_max": normalization.source_bounds_max.tolist(),
            "source_center": normalization.source_center.tolist(),
            "source_extent": normalization.source_extent.tolist(),
            "world_center": normalization.world_center.tolist(),
            "target_longest_extent": normalization.target_longest_extent,
            "uniform_scale": normalization.uniform_scale,
        },
        "load_seconds": load_seconds,
    }

    view_count = len(view_configs)
    output_root = reset_output_directory(
        args.output_dir,
        protected_files=(config_path, ply_path),
    )
    summary_views = []
    print(
        f"Loaded {source_count} Gaussians, SH degree {sh_degree}, "
        f"gsplat={shared_metadata['gsplat_version']}, device={device}",
        flush=True,
    )
    for start in range(0, view_count, args.view_batch_size):
        stop = min(start + args.view_batch_size, view_count)
        batch_started = time.perf_counter()
        viewmats = torch.from_numpy(np.ascontiguousarray(view_matrices[start:stop])).to(
            device
        )
        camera_intrinsics = torch.from_numpy(
            np.ascontiguousarray(intrinsics[start:stop])
        ).to(device)
        with torch.inference_mode():
            rendered, alpha, _ = rasterization(
                means=means,
                quats=quaternions,
                scales=scales,
                opacities=opacities,
                colors=sh_coefficients,
                viewmats=viewmats,
                Ks=camera_intrinsics,
                width=args.width,
                height=args.height,
                near_plane=args.near_plane,
                far_plane=args.far_plane,
                radius_clip=args.radius_clip,
                sh_degree=sh_degree,
                packed=True,
                backgrounds=None,
                render_mode="RGB",
                rasterize_mode="antialiased" if args.antialiased else "classic",
                camera_model="pinhole",
            )
        torch.cuda.synchronize(device)
        rendered_numpy = rendered.detach().cpu().numpy()
        alpha_numpy = alpha.detach().cpu().numpy()
        rendered_numpy += (1.0 - alpha_numpy) * background_numpy
        batch_seconds = time.perf_counter() - batch_started
        for offset, index in enumerate(range(start, stop)):
            output = (
                output_root / f"view_{index:02d}" if view_count > 1 else output_root
            )
            write_view_outputs(
                output,
                view_configs[index],
                config_path,
                ply_path,
                rendered_numpy[offset],
                alpha_numpy[offset, ..., 0],
                args,
                index,
                view_count,
                shared_metadata,
                batch_seconds,
            )
            summary_views.append(
                {
                    "index": index,
                    "output_dir": str(output),
                    "camera": copy.deepcopy(view_configs[index]["camera"]),
                }
            )
            print(f"Rendered view {index + 1}/{view_count}: {output / 'rgb.png'}")

    summary = {
        "experiment": "Graphdeco PLY rendered with gsplat",
        "scene_config": str(config_path),
        "output_dir": str(output_root),
        "view_count": view_count,
        "view_batch_size": args.view_batch_size,
        **shared_metadata,
        "views": summary_views,
    }
    if view_count > 1:
        (output_root / "run_metadata.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
