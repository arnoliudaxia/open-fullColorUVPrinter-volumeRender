#!/usr/bin/env python3
"""Render OBJ/GLB base colors without lighting (or opt into path tracing)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import drjit as dr
import mitsuba as mi
import numpy as np
from PIL import Image
import trimesh


VARIANT = "cuda_ad_rgb"
SAMPLER_TYPE = "ldsampler"
HERE = Path(__file__).resolve().parent
DEFAULT_SCENE_CONFIG = HERE.parent / "examples" / "ColorWheelSaturated" / "colorwheel_scene.json"
DEFAULT_OUTPUT = HERE.parent / "outputs" / "mesh"

mi.set_variant(VARIANT)


class UnlitIntegrator(mi.SamplingIntegrator):
    """Read base color at the first visible surface, without light transport."""

    def __init__(self) -> None:
        super().__init__(mi.Properties())

    def sample(
        self,
        scene: mi.Scene,
        sampler: mi.Sampler,
        ray: mi.RayDifferential3f,
        medium: mi.Medium | None = None,
        active: mi.Bool | bool = True,
    ) -> tuple[mi.Spectrum, mi.Bool, list[mi.Float]]:
        del sampler, medium
        si = scene.ray_intersect(
            ray, ray_flags=mi.RayFlags.All, coherent=True, active=active
        )
        hit = active & si.is_valid()
        # All mesh loaders attach a principled BSDF. Read its texture directly;
        # evaluating/sampling the BSDF would introduce shading and highlights.
        color = si.bsdf(ray).eval_attribute_3("base_color", si, active=hit)
        return mi.Spectrum(dr.select(hit, color, 0.0)), hit, []


class SurfaceMaskIntegrator(mi.SamplingIntegrator):
    """Return one for primary rays hitting any mesh and zero for misses."""

    def __init__(self) -> None:
        super().__init__(mi.Properties())

    def sample(
        self,
        scene: mi.Scene,
        sampler: mi.Sampler,
        ray: mi.RayDifferential3f,
        medium: mi.Medium | None = None,
        active: mi.Bool | bool = True,
    ) -> tuple[mi.Spectrum, mi.Bool, list[mi.Float]]:
        del sampler, medium
        hit = scene.ray_test(ray, coherent=False, active=active)
        return mi.Spectrum(dr.select(hit, 1.0, 0.0)), hit, []


def render_surface_mask(
    integrator: SurfaceMaskIntegrator,
    scene: mi.Scene,
    sensor: mi.Sensor,
    args: argparse.Namespace,
) -> np.ndarray:
    """Render an antialiased material- and illumination-independent mask."""
    image = integrator.render(
        scene,
        sensor=sensor,
        spp=args.spp,
        seed=args.seed,
    )
    dr.eval(image)
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    expected = (args.height, args.width)
    if array.shape != expected or not np.all(np.isfinite(array)):
        raise RuntimeError(
            f"mask renderer returned invalid image {array.shape}, expected {expected}"
        )
    return np.ascontiguousarray(np.clip(array, 0.0, 1.0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-config", type=Path, default=DEFAULT_SCENE_CONFIG
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--spp", type=int, default=256)
    parser.add_argument("--seed", type=int, default=61000)
    parser.add_argument(
        "--integrator",
        choices=("unlit", "path"),
        default="unlit",
        help="unlit: direct base colors (default); path: physically lit rendering",
    )
    parser.add_argument(
        "--max-depth", type=int, default=12, help="path mode only: maximum path depth"
    )
    parser.add_argument(
        "--orbit-views",
        type=int,
        default=1,
        help="render this many equally spaced views around the camera target",
    )
    parser.add_argument(
        "--sphere-views",
        type=int,
        default=1,
        help="render this many approximately uniform Fibonacci-sphere views",
    )
    parser.add_argument(
        "--show-emitters",
        action="store_true",
        help="Path mode only: make the environment visible to the camera.",
    )
    args = parser.parse_args()

    for name in ("width", "height", "spp", "max_depth"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.orbit_views <= 0:
        parser.error("--orbit-views must be positive")
    if args.sphere_views <= 0:
        parser.error("--sphere-views must be positive")
    if args.orbit_views > 1 and args.sphere_views > 1:
        parser.error("--orbit-views and --sphere-views cannot both exceed 1")
    spp_root = math.isqrt(args.spp)
    if spp_root * spp_root != args.spp or args.spp & (args.spp - 1):
        parser.error(
            "ldsampler spp must be a square power of two "
            "(for example 4, 16, 64, 256, or 1024)"
        )
    return args


def vector(
    value: object,
    label: str,
    *,
    length: int = 3,
) -> tuple[float, ...]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != length
    ):
        raise ValueError(f"{label} must contain {length} numbers")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{label} must contain only finite numbers")
    return result


def finite_float(value: object, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def require_dict(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def resolve_asset(config_path: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty path")
    path = Path(value)
    if not path.is_absolute():
        path = config_path.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def load_config(path: Path) -> dict[str, Any]:
    path = path.resolve()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid scene JSON in {path}: {error}") from error
    config = require_dict(config, "scene configuration")
    if config.get("schema_version") != 1:
        raise ValueError("scene schema_version must be 1")
    if config.get("coordinate_space") != "normalized_mesh":
        raise ValueError("coordinate_space must be 'normalized_mesh'")
    return config


def absolutize_asset_paths(
    config_path: Path, config: dict[str, Any]
) -> dict[str, Any]:
    """Deep-copy a scene config, resolving relative asset paths to absolute.

    The optimization pipeline loads the per-view ``scene_config.json`` straight
    from the render output folder, where relative ``mesh.obj`` / ``texture``
    paths would otherwise resolve against the wrong directory.
    """
    result = copy.deepcopy(config)
    mesh = result.get("mesh")
    if isinstance(mesh, dict):
        for key in ("obj", "glb", "texture"):
            value = mesh.get(key)
            if isinstance(value, str) and value:
                path = Path(value)
                if not path.is_absolute():
                    mesh[key] = str((config_path.parent / path).resolve())
    return result


def read_obj_bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[tuple[float, float, float]] = []
    with path.open(encoding="utf-8", errors="strict") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.startswith("v "):
                continue
            fields = line.split()
            if len(fields) < 4:
                raise ValueError(f"{path}:{line_number}: invalid vertex")
            vertices.append(tuple(float(value) for value in fields[1:4]))
    if not vertices:
        raise ValueError(f"{path} contains no vertices")
    array = np.asarray(vertices, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{path} contains a non-finite vertex")
    return array.min(axis=0), array.max(axis=0)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB reflectance values to linear RGB."""
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )


def load_vertex_color_obj(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load OBJ polygon faces and ``v x y z r g b`` vertex colors."""
    positions: list[tuple[float, float, float]] = []
    colors: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    with path.open(encoding="utf-8", errors="strict") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                if len(fields) != 7:
                    raise ValueError(
                        f"{path}:{line_number}: vertex colors require "
                        "'v x y z r g b' records"
                    )
                values = tuple(float(value) for value in fields[1:])
                positions.append(values[:3])
                colors.append(values[3:])
            elif fields[0] == "f":
                if len(fields) < 4:
                    raise ValueError(
                        f"{path}:{line_number}: faces need at least three vertices"
                    )
                try:
                    raw_indices = tuple(
                        int(value.split("/", maxsplit=1)[0]) for value in fields[1:]
                    )
                except ValueError as error:
                    raise ValueError(
                        f"{path}:{line_number}: invalid face position index"
                    ) from error
                if any(index == 0 for index in raw_indices):
                    raise ValueError(
                        f"{path}:{line_number}: OBJ position indices cannot be zero"
                    )
                polygon = tuple(
                    index - 1 if index > 0 else len(positions) + index
                    for index in raw_indices
                )
                # OBJ polygons are assumed to be planar and consistently ordered.
                # A fan preserves the original per-vertex colors without creating
                # interpolated vertices.
                faces.extend(
                    (polygon[0], polygon[index], polygon[index + 1])
                    for index in range(1, len(polygon) - 1)
                )
    if not positions or not faces:
        raise ValueError(f"{path}: no colored vertices or polygon faces")
    position_array = np.asarray(positions, dtype=np.float32)
    color_array = np.asarray(colors, dtype=np.float32)
    face_array = np.asarray(faces, dtype=np.uint32)
    if not np.all(np.isfinite(position_array)) or not np.all(np.isfinite(color_array)):
        raise ValueError(f"{path}: vertices or colors contain non-finite values")
    if np.any((color_array < 0.0) | (color_array > 1.0)):
        raise ValueError(f"{path}: vertex colors must be in [0, 1]")
    if np.any(face_array >= len(position_array)):
        raise ValueError(f"{path}: face references a missing vertex")
    return position_array, color_array, face_array


def euler_transform(
    rotation_degrees_xyz: tuple[float, ...],
) -> mi.ScalarTransform4f:
    transform = mi.ScalarTransform4f
    rx, ry, rz = rotation_degrees_xyz
    return (
        transform().rotate([0, 0, 1], rz)
        @ transform().rotate([0, 1, 0], ry)
        @ transform().rotate([1, 0, 0], rx)
    )


def prepare_mesh(
    config_path: Path,
    mesh_config: dict[str, Any],
) -> tuple[dict[str, Any] | mi.Mesh, dict[str, Any]]:
    obj_path = resolve_asset(config_path, mesh_config.get("obj"), "mesh.obj")
    color_source = mesh_config.get("color_source", "texture")
    if color_source not in {"texture", "vertex_color"}:
        raise ValueError("mesh.color_source must be 'texture' or 'vertex_color'")
    if color_source == "vertex_color":
        positions, colors, faces = load_vertex_color_obj(obj_path)
        bounds_min = positions.min(axis=0)
        bounds_max = positions.max(axis=0)
    else:
        positions = colors = faces = None
        bounds_min, bounds_max = read_obj_bounds(obj_path)
    source_extent = bounds_max - bounds_min
    source_longest_extent = float(source_extent.max())
    if source_longest_extent <= 0.0:
        raise ValueError(f"{obj_path} has a degenerate bounding box")

    center = vector(mesh_config.get("center"), "mesh.center")
    rotation = vector(
        mesh_config.get("rotation_degrees_xyz"),
        "mesh.rotation_degrees_xyz",
    )
    longest_extent = finite_float(
        mesh_config.get("longest_extent"), "mesh.longest_extent"
    )
    if longest_extent <= 0.0:
        raise ValueError("mesh.longest_extent must be positive")

    source_center = 0.5 * (bounds_min + bounds_max)
    uniform_scale = longest_extent / source_longest_extent
    to_world = (
        mi.ScalarTransform4f().translate(center)
        @ euler_transform(rotation)
        @ mi.ScalarTransform4f().scale(uniform_scale)
        @ mi.ScalarTransform4f().translate((-source_center).tolist())
    )
    metadata: dict[str, Any] = {
        "obj": str(obj_path),
        "color_source": color_source,
        "source_bounds_min": bounds_min.tolist(),
        "source_bounds_max": bounds_max.tolist(),
        "source_center": source_center.tolist(),
        "source_extent": source_extent.tolist(),
        "normalized_longest_extent": longest_extent,
        "world_center": list(center),
        "rotation_degrees_xyz": list(rotation),
        "uniform_scale": uniform_scale,
    }
    if color_source == "texture":
        texture_path = resolve_asset(
            config_path, mesh_config.get("texture"), "mesh.texture"
        )
        metadata["texture"] = str(texture_path)
        shape: dict[str, Any] | mi.Mesh = {
            "type": "obj",
            "filename": str(obj_path),
            "to_world": to_world,
            "face_normals": False,
            "bsdf": {
                "type": "principled",
                "base_color": {
                    "type": "bitmap",
                    "filename": str(texture_path),
                    "raw": False,
                },
            },
        }
    else:
        assert positions is not None and colors is not None and faces is not None
        matrix = np.asarray(to_world.matrix, dtype=np.float32)
        homogeneous_positions = np.concatenate(
            (positions, np.ones((len(positions), 1), dtype=np.float32)), axis=1
        )
        world_positions = (homogeneous_positions @ matrix.T)[:, :3]
        mesh = mi.Mesh("vertex-colored mesh", len(positions), len(faces))
        parameters = mi.traverse(mesh)
        parameters["vertex_positions"] = mi.Float(
            np.ascontiguousarray(world_positions).ravel()
        )
        parameters["faces"] = mi.UInt32(faces.ravel())
        parameters.update()
        mesh.add_attribute(
            "vertex_color", 3, np.ascontiguousarray(srgb_to_linear(colors)).ravel()
        )
        shape = mesh
        metadata["vertex_count"] = len(positions)
        metadata["face_count"] = len(faces)
    return shape, metadata


def prepare_glb_meshes(
    config_path: Path,
    mesh_config: dict[str, Any],
) -> tuple[list[mi.Mesh], dict[str, Any]]:
    """Load a glTF binary as transformed Mitsuba meshes with PBR materials."""
    glb_path = resolve_asset(config_path, mesh_config.get("glb"), "mesh.glb")
    loaded = trimesh.load(glb_path, force="scene")
    source_bounds = np.asarray(loaded.bounds, dtype=np.float64)
    bounds_min, bounds_max = source_bounds
    source_extent = bounds_max - bounds_min
    source_longest_extent = float(source_extent.max())
    if source_longest_extent <= 0.0:
        raise ValueError(f"{glb_path} has a degenerate bounding box")

    center = vector(mesh_config.get("center"), "mesh.center")
    rotation = vector(
        mesh_config.get("rotation_degrees_xyz"),
        "mesh.rotation_degrees_xyz",
    )
    longest_extent = finite_float(
        mesh_config.get("longest_extent"), "mesh.longest_extent"
    )
    if longest_extent <= 0.0:
        raise ValueError("mesh.longest_extent must be positive")
    source_center = 0.5 * (bounds_min + bounds_max)
    uniform_scale = longest_extent / source_longest_extent
    normalization = np.asarray(
        (
            mi.ScalarTransform4f().translate(center)
            @ euler_transform(rotation)
            @ mi.ScalarTransform4f().scale(uniform_scale)
            @ mi.ScalarTransform4f().translate((-source_center).tolist())
        ).matrix,
        dtype=np.float64,
    )

    shapes: list[mi.Mesh] = []
    material_records: list[dict[str, Any]] = []
    for mesh_index, source in enumerate(loaded.dump(concatenate=False)):
        positions = np.asarray(source.vertices, dtype=np.float32)
        faces = np.asarray(source.faces, dtype=np.uint32)
        homogeneous = np.concatenate(
            (positions, np.ones((len(positions), 1), dtype=np.float32)), axis=1
        )
        positions = (homogeneous @ normalization.T)[:, :3].astype(np.float32)
        shape = mi.Mesh(f"glTF mesh {mesh_index}", len(positions), len(faces))
        parameters = mi.traverse(shape)
        parameters["vertex_positions"] = mi.Float(
            np.ascontiguousarray(positions).ravel()
        )
        parameters["faces"] = mi.UInt32(np.ascontiguousarray(faces).ravel())
        uv = getattr(source.visual, "uv", None)
        if uv is not None:
            # glTF and Mitsuba bitmap textures use opposite vertical origins.
            texcoords = np.asarray(uv, dtype=np.float32).copy()
            texcoords[:, 1] = 1.0 - texcoords[:, 1]
            parameters["vertex_texcoords"] = mi.Float(
                np.ascontiguousarray(texcoords).ravel()
            )
        parameters.update()

        material = source.visual.material
        base_image = getattr(material, "baseColorTexture", None)
        raw_base_factor = getattr(material, "baseColorFactor", [255, 255, 255, 255])
        base_factor = np.asarray(raw_base_factor, dtype=np.float32).reshape(-1)
        # Some GLB/trimesh combinations expose an absent factor as scalar NaN;
        # treat that as the neutral white factor rather than indexing a scalar.
        if base_factor.size == 0 or not np.all(np.isfinite(base_factor)):
            base_factor = np.full(4, 255.0, dtype=np.float32)
        elif base_factor.size == 1:
            base_factor = np.repeat(base_factor, 4)
        if np.max(base_factor) <= 1.0:
            base_factor = base_factor * 255.0
        base_factor = base_factor[:3] / 255.0
        if base_image is not None and base_image.size == (1, 1):
            pixel = np.asarray(base_image.convert("RGB"), dtype=np.float32)[0, 0]
            color = (pixel / 255.0) * base_factor
            base_color = {"type": "srgb", "color": color.tolist()}
        elif base_image is not None and uv is not None:
            pixels = np.asarray(base_image.convert("RGB"), dtype=np.float32) / 255.0
            base_color: dict[str, Any] = {
                "type": "bitmap",
                # Float bitmaps are linear in Mitsuba; explicitly decode sRGB
                # rather than relying on raw=False to tag a float bitmap.
                "bitmap": mi.Bitmap(np.ascontiguousarray(srgb_to_linear(pixels))),
                "raw": True,
            }
        else:
            base_color = {"type": "srgb", "color": base_factor.tolist()}
        metallic = float(getattr(material, "metallicFactor", 0.0) or 0.0)
        roughness = float(getattr(material, "roughnessFactor", 1.0) or 0.0)
        transmission = 0.0
        extensions = getattr(material, "extensions", None) or {}
        transmission_data = extensions.get("KHR_materials_transmission", {})
        transmission = float(transmission_data.get("transmissionFactor", 0.0))
        bsdf: dict[str, Any] = {
            "type": "principled",
            "base_color": base_color,
            "metallic": metallic,
            "roughness": max(0.001, roughness),
            "spec_trans": transmission,
        }
        shape.set_bsdf(mi.load_dict(bsdf))
        shapes.append(shape)
        material_records.append(
            {
                "name": getattr(material, "name", None),
                "metallic": metallic,
                "roughness": roughness,
                "transmission": transmission,
                "has_base_color_texture": base_image is not None,
            }
        )

    metadata = {
        "glb": str(glb_path),
        "color_source": "gltf_pbr",
        "source_bounds_min": bounds_min.tolist(),
        "source_bounds_max": bounds_max.tolist(),
        "source_center": source_center.tolist(),
        "source_extent": source_extent.tolist(),
        "normalized_longest_extent": longest_extent,
        "world_center": list(center),
        "rotation_degrees_xyz": list(rotation),
        "uniform_scale": uniform_scale,
        "mesh_count": len(shapes),
        "materials": material_records,
    }
    return shapes, metadata

def validate_camera(
    camera: dict[str, Any],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float]:
    position = vector(camera.get("position"), "camera.position")
    target = vector(camera.get("target"), "camera.target")
    up = vector(camera.get("up"), "camera.up")
    fov = finite_float(camera.get("fov_degrees"), "camera.fov_degrees")
    view = np.asarray(target) - np.asarray(position)
    if np.linalg.norm(view) <= 1e-9:
        raise ValueError("camera.position and camera.target must differ")
    if np.linalg.norm(np.cross(view, np.asarray(up))) <= 1e-9:
        raise ValueError("camera.up must not be parallel to the view direction")
    if not 1.0 <= fov < 179.0:
        raise ValueError("camera.fov_degrees must be in [1, 179)")
    return position, target, up, fov


def build_scene(
    args: argparse.Namespace,
    config_path: Path,
    config: dict[str, Any],
) -> tuple[mi.Scene, mi.Sensor, dict[str, Any]]:
    mesh_config = require_dict(config.get("mesh"), "mesh")
    camera_config = require_dict(config.get("camera"), "camera")
    environment = require_dict(config.get("environment"), "environment")
    material = require_dict(config.get("material"), "material")

    if material.get("type") != "principled":
        raise ValueError("material.type must be 'principled'")
    roughness = finite_float(material.get("roughness"), "material.roughness")
    metallic = finite_float(material.get("metallic"), "material.metallic")
    if not 0.0 <= roughness <= 1.0 or not 0.0 <= metallic <= 1.0:
        raise ValueError("material roughness and metallic must be in [0, 1]")
    if mesh_config.get("glb") is not None:
        shapes, mesh_metadata = prepare_glb_meshes(config_path, mesh_config)
    else:
        shape, mesh_metadata = prepare_mesh(config_path, mesh_config)
        if isinstance(shape, mi.Mesh):
            shape.set_bsdf(
                mi.load_dict(
                    {
                        "type": "principled",
                        "base_color": {
                            "type": "mesh_attribute",
                            "name": "vertex_color",
                        },
                        "roughness": roughness,
                        "metallic": metallic,
                    }
                )
            )
        else:
            shape["bsdf"]["roughness"] = roughness
            shape["bsdf"]["metallic"] = metallic
        shapes = [shape]

    position, target, up, fov = validate_camera(camera_config)
    sensor = mi.load_dict(
        {
            "type": "perspective",
            "fov": fov,
            "to_world": mi.ScalarTransform4f().look_at(
                origin=position, target=target, up=up
            ),
            "sampler": {"type": SAMPLER_TYPE},
            "film": {
                "type": "hdrfilm",
                "width": args.width,
                "height": args.height,
                "file_format": "openexr",
                "pixel_format": "rgb",
                "component_format": "float32",
                "rfilter": {"type": "box"},
            },
        }
    )

    if environment.get("type") != "constant":
        raise ValueError("environment.type must be 'constant'")
    radiance = np.asarray(
        vector(environment.get("radiance_rgb"), "environment.radiance_rgb"),
        dtype=np.float64,
    )
    scale = finite_float(environment.get("scale"), "environment.scale")
    if np.any(radiance < 0.0) or scale < 0.0:
        raise ValueError("environment radiance and scale must be non-negative")
    scene_description: dict[str, Any] = {
            "type": "scene",
            "integrator": UnlitIntegrator() if args.integrator == "unlit" else {
                "type": "path",
                "max_depth": args.max_depth,
                "rr_depth": 5,
                "hide_emitters": not args.show_emitters,
            },
            "environment": {
                "type": "constant",
                "radiance": {
                    "type": "rgb",
                    "value": (radiance * scale).tolist(),
                },
            },
        }
    for shape_index, shape in enumerate(shapes):
        scene_description[f"mesh_{shape_index:03d}"] = shape
    scene = mi.load_dict(scene_description)
    metadata = {
        "mesh": mesh_metadata,
        "camera": {
            "position": list(position),
            "target": list(target),
            "up": list(up),
            "fov_degrees": fov,
        },
        "environment": {
            "radiance_rgb": radiance.tolist(),
            "scale": scale,
        },
        "material": {
            "type": "principled",
            "roughness": roughness,
            "metallic": metallic,
        },
    }
    return scene, sensor, metadata


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    clipped = np.clip(linear, 0.0, None)
    return np.where(
        clipped <= 0.0031308,
        12.92 * clipped,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    )


def main() -> None:
    args = parse_args()
    config_path = args.scene_config.resolve()
    config = load_config(config_path)
    base_output = args.output_dir
    view_count = max(args.orbit_views, args.sphere_views)
    mask_integrator = SurfaceMaskIntegrator()
    for view_index in range(view_count):
        view_config = copy.deepcopy(config)
        if args.orbit_views > 1:
            camera = require_dict(view_config.get("camera"), "camera")
            position = np.asarray(vector(camera.get("position"), "camera.position"))
            target = np.asarray(vector(camera.get("target"), "camera.target"))
            offset = position - target
            angle = 2.0 * math.pi * view_index / view_count
            cosine, sine = math.cos(angle), math.sin(angle)
            camera["position"] = [
                float(target[0] + cosine * offset[0] - sine * offset[1]),
                float(target[1] + sine * offset[0] + cosine * offset[1]),
                float(target[2] + offset[2]),
            ]
            args.output_dir = base_output / f"view_{view_index:02d}"
        elif args.sphere_views > 1:
            camera = require_dict(view_config.get("camera"), "camera")
            position = np.asarray(vector(camera.get("position"), "camera.position"))
            target = np.asarray(vector(camera.get("target"), "camera.target"))
            radius = float(np.linalg.norm(position - target))
            golden_angle = math.pi * (3.0 - math.sqrt(5.0))
            z = 1.0 - 2.0 * (view_index + 0.5) / view_count
            radial = math.sqrt(max(0.0, 1.0 - z * z))
            azimuth = golden_angle * view_index
            direction = np.asarray(
                [radial * math.cos(azimuth), radial * math.sin(azimuth), z]
            )
            camera["position"] = (target + radius * direction).tolist()
            camera["up"] = [0.0, 0.0, 1.0] if abs(z) < 0.99 else [0.0, 1.0, 0.0]
            args.output_dir = base_output / f"view_{view_index:02d}"

        started = time.perf_counter()
        scene, sensor, scene_metadata = build_scene(args, config_path, view_config)
        print(
            f"Mitsuba {mi.__version__}, variant={mi.variant()}, "
            f"integrator={args.integrator}, view={view_index + 1}/{view_count}, "
            f"seed={args.seed}, spp={args.spp}",
            flush=True,
        )
        image = mi.render(scene, sensor=sensor, spp=args.spp, seed=args.seed)
        dr.eval(image)
        linear_rgb = np.asarray(image, dtype=np.float32)
        expected = (args.height, args.width, 3)
        if linear_rgb.shape != expected:
            raise RuntimeError(f"renderer returned invalid image {linear_rgb.shape}")
        nonfinite_count = int(np.count_nonzero(~np.isfinite(linear_rgb)))
        if nonfinite_count:
            print(
                f"Warning: replacing {nonfinite_count} non-finite channel "
                "samples with zero",
                flush=True,
            )
            linear_rgb = np.nan_to_num(
                linear_rgb, nan=0.0, posinf=0.0, neginf=0.0
            )
        mask = render_surface_mask(mask_integrator, scene, sensor, args)

        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        scene_config_path = output / "scene_config.json"
        scene_config_path.write_text(
            json.dumps(
                absolutize_asset_paths(config_path, view_config),
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        exr_path = output / "linear_rgb.exr"
        png_path = output / "rgb.png"
        npz_path = output / "rgb.npz"
        mask_exr_path = output / "mask.exr"
        mask_png_path = output / "mask.png"
        mask_npz_path = output / "mask.npz"
        mi.Bitmap(np.ascontiguousarray(linear_rgb)).write(str(exr_path))
        display_rgb = np.clip(linear_to_srgb(linear_rgb), 0.0, 1.0)
        Image.fromarray(
            np.rint(display_rgb * 255.0).astype(np.uint8), mode="RGB"
        ).save(png_path)
        np.savez_compressed(
            npz_path,
            linear_srgb=linear_rgb,
            srgb=display_rgb.astype(np.float32),
        )
        mi.Bitmap(mask[..., np.newaxis]).write(str(mask_exr_path))
        Image.fromarray(np.rint(mask * 255.0).astype(np.uint8)).save(mask_png_path)
        np.savez_compressed(
            mask_npz_path,
            coverage=mask,
            binary=mask >= 0.5,
        )

        elapsed = time.perf_counter() - started
        metadata = {
            "experiment": "surface mesh rendering with silhouette mask",
            "scene_config": str(config_path),
            "variant": VARIANT,
            "integrator": args.integrator,
            "lighting_enabled": args.integrator == "path",
            "sampler": SAMPLER_TYPE,
            "seed": args.seed,
            "spp": args.spp,
            "max_depth": args.max_depth,
            "show_emitters": args.show_emitters,
            "orbit_views": args.orbit_views,
            "sphere_views": args.sphere_views,
            "orbit_view_index": view_index,
            "resolution": [args.width, args.height],
            "elapsed_seconds": elapsed,
            **scene_metadata,
            "outputs": {
                "scene_config": str(scene_config_path),
                "linear_rgb_exr": str(exr_path),
                "rgb_png": str(png_path),
                "rgb_npz": str(npz_path),
                "mask_exr": str(mask_exr_path),
                "mask_png": str(mask_png_path),
                "mask_npz": str(mask_npz_path),
            },
        }
        metadata_path = output / "run_metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Done in {elapsed:.3f}s: {png_path}", flush=True)


if __name__ == "__main__":
    main()
