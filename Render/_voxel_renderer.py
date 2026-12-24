"""Mitsuba volume rendering and output helpers for Render/render_voxel.py."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VARIANT = "cuda_ad_mono"
SAMPLER_TYPE = "independent"
HG_G = 0.4
DEFAULT_XY_DPI = 300.0
DEFAULT_LAYER_THICKNESS_UM = 14.0
mi.set_variant(VARIANT)

from Render.checkpoints import (  # noqa: E402
    intermediate_spp, merge_checkpoint, render_progressive, sample_batches,
)
from Render.dielectric import trace_dielectric_band, validate_camera, validate_shell  # noqa: E402
from Render.metering import meter_light  # noqa: E402
from Render.volume_paths import trace_band  # noqa: E402
from Render.scene_layout import (  # noqa: E402
    load_scene_layout,
    resolve_lighting,
    with_camera_light,
)

from utility.contact_sheet import save_contact_sheet  # noqa: E402

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message='.*"SciPy" related API features are not available.*'
    )
    warnings.filterwarnings(
        "ignore", message='.*"Matplotlib" related API features are not available.*'
    )
    from utility.color import (  # noqa: E402
        spectral_radiance_to_xyz,
        xyz_array_to_srgb,
    )


SOURCE_DIR = ROOT / "examples" / "Part0OnWhiteNoBlack"
DEFAULT_OUTPUT = ROOT / "outputs" / "voxel"

# Mitsuba D65 averaged over each normalized 10 nm interval
# [center - 5 nm, center + 5 nm]. These are scalar emitter radiances in mono.
D65_BAND_AVERAGES = np.asarray(
    [
        0.8114648521,
        0.9155574858,
        0.9328008503,
        0.9070822090,
        1.0516425699,
        1.1676112831,
        1.1853086770,
        1.1653081775,
        1.1606489718,
        1.1087940753,
        1.1019681215,
        1.0870940387,
        1.0659747839,
        1.0799877942,
        1.0583154738,
        1.0463404357,
        1.0106073946,
        0.9770370811,
        0.9593025267,
        0.9064728796,
        0.9069956660,
        0.9031793416,
        0.8826995283,
        0.8474076867,
        0.8403131008,
        0.8132467210,
        0.8126376033,
        0.8234628856,
        0.7850005060,
        0.7174694359,
        0.7244189203,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class Material:
    name: str
    index: int
    wavelengths_nm: np.ndarray
    sigma_t_per_layer: np.ndarray
    albedo: np.ndarray


class PackedMaterialGrid:
    """GPU-resident packed material indices."""

    def __init__(
        self,
        packed: np.ndarray,
        shape_zyx: tuple[int, int, int],
        to_world: mi.ScalarTransform4f,
    ) -> None:
        self.nz, self.ny, self.nx = shape_zyx
        self.packed_x = (self.nx + 1) // 2
        expected = (self.nz, self.ny, self.packed_x)
        if packed.shape != expected or packed.dtype != np.uint8:
            raise ValueError(
                f"packed grid must be uint8 with shape {expected}, "
                f"got {packed.dtype} {packed.shape}"
            )

        self.data = mi.UInt8(np.ascontiguousarray(packed).ravel())
        dr.eval(self.data)
        dr.make_opaque(self.data)
        self.to_world = to_world

    def local_voxel_coordinates(
        self, local: mi.Point3f,
    ) -> tuple[mi.UInt32, mi.UInt32, mi.UInt32]:
        ix = mi.UInt32(dr.clip(dr.floor(local.x * self.nx), 0, self.nx - 1))
        iy = mi.UInt32(dr.clip(dr.floor(local.y * self.ny), 0, self.ny - 1))
        iz = mi.UInt32(dr.clip(dr.floor(local.z * self.nz), 0, self.nz - 1))
        return ix, iy, iz

    def lookup_indices(
        self, ix: mi.UInt32, iy: mi.UInt32, iz: mi.UInt32, active: mi.Bool | bool,
    ) -> mi.UInt32:
        offset = (iz * self.ny + iy) * self.packed_x + (ix >> 1)
        packed_value = mi.UInt32(
            dr.gather(mi.UInt8, self.data, offset, active)
        )
        return (packed_value >> ((ix & 1) * 4)) & 0x0F


def image_size(width, height, layouts):
    """Respect a saved frame when either dimension is unspecified."""
    if width is not None and height is not None:
        return width, height
    aspects = {layout.camera_aspect_ratio for layout in layouts if layout.camera_aspect_ratio}
    if not aspects:
        return (512 if width is None else width, 512 if height is None else height)
    ratios = {int(w) / int(h) for w, h in (value.split(':') for value in aspects)}
    if len(ratios) > 1:
        raise ValueError('Scene aspect ratios differ; render separately or specify both --width and --height')
    ratio = ratios.pop()
    if width is None and height is None:
        if ratio >= 1:
            width = 512
        else:
            height = 512
    if height is None:
        return width, max(1, round(width / ratio))
    return max(1, round(height * ratio)), height


def material_settings(path: Path, reference_um: float):
    """Read the joint-fit HG and 31-band dielectric parameters as a unit."""
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or data.get('wavelengths_nm') != list(range(400, 701, 10)):
        raise ValueError('Material settings require wavelengths_nm 400..700 at 10 nm intervals')
    if data.get('layer_thickness_um') != reference_um:
        raise ValueError('Material settings layer_thickness_um differs from --material-reference-layer-um')
    g, ior = data.get('g'), data.get('n')
    if type(g) not in (float, int) or not -1 < g < 1:
        raise ValueError('Material settings require -1 < g < 1')
    if not isinstance(ior, list) or len(ior) != len(D65_BAND_AVERAGES) or not all(
            type(n) in (float, int) and math.isfinite(n) and n >= 1 for n in ior):
        raise ValueError('Material settings require 31 finite refractive indices n >= 1')
    return float(g), tuple(ior)


def parse_args(configure_parser=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--voxel-npz",
        type=Path,
        default=SOURCE_DIR / "part0OnWhiteNoBlack.npz",
    )
    parser.add_argument(
        "--scene-config",
        dest="scene_configs",
        action="append",
        type=Path,
        help=(
            "Voxel scene layout. Repeat to render multiple views; "
            "camera lights follow each view individually."
        ),
    )
    lights = parser.add_mutually_exclusive_group()
    lights.add_argument(
        "--light", choices=("environment", "area"),
        help="Override scene lighting. Dielectric boundaries trace both light types from the camera.",
    )
    # Accept older lighting-only commands without exposing duplicate controls.
    lights.add_argument("--camera-light", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--hide-emitters", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--no-auto-meter", action="store_true",
        help="Use the configured light scale without per-view metering",
    )
    parser.add_argument(
        "--material-map",
        type=Path,
        default=ROOT / "config" / "Material" / "material_index.json",
    )
    parser.add_argument(
        "--material-dir",
        type=Path,
        default=ROOT / "config" / "Material",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--xy-dpi", type=float, default=DEFAULT_XY_DPI, help="Fallback DPI for both axes")
    parser.add_argument("--x-dpi", type=float, help="Override X-axis DPI")
    parser.add_argument("--y-dpi", type=float, help="Override Y-axis DPI")
    parser.add_argument(
        "--layer-thickness-um",
        type=float,
        default=DEFAULT_LAYER_THICKNESS_UM,
    )
    parser.add_argument(
        "--material-reference-layer-um", type=float,
        help="Thickness used to calibrate CSV extinction; defaults to the voxel layer thickness",
    )
    parser.add_argument("--scene-units-per-mm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=61000)
    parser.add_argument("--width", type=int, help="Width in pixels; omit to follow the scene aspect ratio")
    parser.add_argument("--height", type=int, help="Height in pixels; omit to follow the scene aspect ratio")
    parser.add_argument(
        "--spp", type=int, default=64,
        help="Samples per pixel per wavelength; any positive integer (default: %(default)s)",
    )
    parser.add_argument(
        "--spp-checkpoints", type=int, nargs="+", metavar="N",
        help="Optional cumulative SPP levels (1..--spp); save only linear RGB EXR at intermediate levels",
    )
    parser.add_argument(
        "--max-depth", type=int, default=96,
        help="Allow up to N-1 volume scattering events (default: %(default)s)",
    )
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument(
        "--boundary-ior", type=float, default=1.5,
        help="Relative resin/air IOR >= 1 (default: %(default)s)",
    )
    boundary.add_argument(
        "--material-settings", type=Path, help="Fitted settings.json with g and per-wavelength resin/air n",
    )
    boundary.add_argument(
        "--no-boundary", dest="boundary_ior", action="store_const", const=None,
        help="Use null boundaries without reflection or refraction; leaves --max-depth unchanged",
    )
    parser.add_argument(
        "--boundary-shape", choices=("box", "cylinder", "voxel"),
        help="Approximate air/resin voxel faces (default), solid box, or local Z cylinder",
    )
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args()
    if args.scene_configs is None:
        args.scene_configs = [SOURCE_DIR / "part0_layout.json"]
    for flag, paths in (
        ("--voxel-npz", [args.voxel_npz]),
        ("--material-map", [args.material_map]),
        ("--scene-config", args.scene_configs),
    ):
        for path in paths:
            if not path.is_file():
                parser.error(f"{flag} file does not exist: {path}")

    if args.x_dpi is None:
        args.x_dpi = args.xy_dpi
    if args.y_dpi is None:
        args.y_dpi = args.xy_dpi
    if args.material_reference_layer_um is None:
        args.material_reference_layer_um = args.layer_thickness_um
    try:
        args.width, args.height = image_size(
            args.width, args.height, (load_scene_layout(path) for path in args.scene_configs)
        )
    except ValueError as exc:
        parser.error(str(exc))
    positive = {
        "xy-dpi": args.xy_dpi,
        "x-dpi": args.x_dpi,
        "y-dpi": args.y_dpi,
        "material-reference-layer-um": args.material_reference_layer_um,
        "layer-thickness-um": args.layer_thickness_um,
        "scene-units-per-mm": args.scene_units_per_mm,
        "width": args.width,
        "height": args.height,
        "spp": args.spp,
        "max-depth": args.max_depth,
    }
    invalid = [name for name, value in positive.items() if not math.isfinite(value) or value <= 0]
    if invalid:
        parser.error(f"these arguments must be positive: {', '.join(invalid)}")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.boundary_ior is not None:
        if not math.isfinite(args.boundary_ior) or args.boundary_ior < 1:
            parser.error("--boundary-ior must be finite and >= 1")
        args.boundary_shape = args.boundary_shape or "voxel"
    elif args.boundary_shape is not None:
        parser.error("--boundary-shape cannot be combined with --no-boundary")
    args.hg_g = HG_G
    try:
        if args.material_settings:
            args.hg_g, args.boundary_ior = material_settings(
                args.material_settings, args.material_reference_layer_um
            )
        args.spp_checkpoints = intermediate_spp(args.spp_checkpoints, args.spp)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return args


def load_material_map(path: Path) -> dict[str, int]:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("bits_per_index") != 4:
        raise ValueError(f"{path} must declare bits_per_index=4")
    mapping = metadata.get("material_to_index")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{path} has no material_to_index mapping")
    result = {str(name): int(index) for name, index in mapping.items()}
    indices = list(result.values())
    if len(indices) != len(set(indices)) or any(
        not 0 <= value <= 15 for value in indices
    ):
        raise ValueError("material indices must be unique 4-bit values")
    if sorted(indices) != list(range(max(indices) + 1)):
        raise ValueError(
            "material indices must be contiguous and start at zero"
        )
    return result


def load_materials(
    directory: Path,
    mapping: dict[str, int],
) -> list[Material]:
    materials: list[Material] = []
    required = {"wavelength_nm", "sigma_t_per_layer", "albedo"}
    for name, index in mapping.items():
        path = directory / f"{name}.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path} is missing columns {sorted(missing)}")
            rows = list(reader)
        wavelengths = np.asarray(
            [float(row["wavelength_nm"]) for row in rows],
            dtype=np.float64,
        )
        sigma_t = np.asarray(
            [float(row["sigma_t_per_layer"]) for row in rows],
            dtype=np.float64,
        )
        albedo = np.asarray(
            [float(row["albedo"]) for row in rows],
            dtype=np.float64,
        )
        if np.any(sigma_t < 0) or np.any((albedo < 0) | (albedo > 1)):
            raise ValueError(f"{path} contains invalid optical coefficients")
        materials.append(
            Material(name, index, wavelengths, sigma_t, albedo)
        )

    materials.sort(key=lambda item: item.index)
    wavelengths = materials[0].wavelengths_nm
    expected = np.arange(400.0, 701.0, 10.0)
    if not np.array_equal(wavelengths, expected):
        raise ValueError(
            "material wavelengths must be 400..700 nm at 10 nm intervals"
        )
    if any(
        not np.array_equal(item.wavelengths_nm, wavelengths)
        for item in materials
    ):
        raise ValueError("all material CSV files must have identical wavelengths")
    if len(wavelengths) != len(D65_BAND_AVERAGES):
        raise ValueError("D65 band table and material wavelengths disagree")
    return materials


def load_packed_voxels(
    path: Path,
    valid_indices: set[int],
) -> tuple[np.ndarray, tuple[int, int, int], set[int]]:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "material_indices_packed",
            "shape_zyx",
            "bits_per_index",
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} is missing arrays {sorted(missing)}")
        packed = np.ascontiguousarray(archive["material_indices_packed"])
        shape = tuple(int(value) for value in archive["shape_zyx"])
        bits = int(archive["bits_per_index"])
    if bits != 4:
        raise ValueError(f"{path} uses {bits} bits per material index")
    if len(shape) != 3 or any(size <= 0 for size in shape):
        raise ValueError(f"{path} has invalid shape_zyx {shape}")
    nz, ny, nx = shape
    expected = (nz, ny, (nx + 1) // 2)
    if packed.dtype != np.uint8 or packed.shape != expected:
        raise ValueError(
            f"packed volume must be uint8 {expected}, "
            f"got {packed.dtype} {packed.shape}"
        )
    observed = set(int(value) for value in np.unique(packed & 0x0F))
    observed.update(
        int(value) for value in np.unique(packed[:, :, : nx // 2] >> 4)
    )
    unknown = observed - valid_indices
    if unknown:
        raise ValueError(
            f"voxel contains unmapped material indices {sorted(unknown)}"
        )
    if nx % 2 and np.any((packed[:, :, -1] >> 4) != 0):
        raise ValueError("odd-width packed volume has non-zero padding")
    return packed, shape, observed


def prepare_geometry(
    args: argparse.Namespace,
    packed: np.ndarray,
    shape_zyx: tuple[int, int, int],
    layout,
) -> tuple[PackedMaterialGrid, float, dict[str, object]]:
    nz, ny, nx = shape_zyx
    x_pitch_mm = 25.4 / args.x_dpi
    y_pitch_mm = 25.4 / args.y_dpi
    z_pitch_mm = args.layer_thickness_um / 1000.0
    extent_mm_xyz = [nx * x_pitch_mm, ny * y_pitch_mm, nz * z_pitch_mm]
    extent_xyz = np.asarray(extent_mm_xyz) * args.scene_units_per_mm
    largest_extent = float(extent_xyz.max())
    center = np.asarray(layout.volume_center, dtype=np.float64) * largest_extent
    rotation_degrees = layout.volume_rotation_degrees_xyz
    transform = mi.ScalarTransform4f
    rotation = (
        transform().rotate([0, 0, 1], rotation_degrees[2])
        @ transform().rotate([0, 1, 0], rotation_degrees[1])
        @ transform().rotate([1, 0, 0], rotation_degrees[0])
    )
    unit_volume_to_world = (
        transform().translate(center.tolist())
        @ rotation
        @ transform().scale(extent_xyz.tolist())
        @ transform().translate([-0.5, -0.5, -0.5])
    )
    grid = PackedMaterialGrid(packed, shape_zyx, unit_volume_to_world)
    layer_scene = z_pitch_mm * args.scene_units_per_mm
    material_layer_scene = args.material_reference_layer_um / 1000.0 * args.scene_units_per_mm
    metadata = {
        "voxel_shape_zyx": list(shape_zyx),
        "xy_dpi": args.x_dpi if args.x_dpi == args.y_dpi else None,
        "xy_pitch_mm": x_pitch_mm if args.x_dpi == args.y_dpi else None,
        "x_dpi": args.x_dpi,
        "y_dpi": args.y_dpi,
        "voxel_pitch_mm_xyz": [x_pitch_mm, y_pitch_mm, z_pitch_mm],
        "layer_thickness_um": args.layer_thickness_um,
        "scene_units_per_mm": args.scene_units_per_mm,
        "extent_mm_xyz": extent_mm_xyz,
        "extent_scene_xyz": extent_xyz.tolist(),
        "largest_extent_scene_units": largest_extent,
        "volume_center_scene_xyz": center.tolist(),
        "volume_rotation_degrees_xyz": list(rotation_degrees),
        "sigma_t_conversion": "sigma_t_per_layer / material_reference_layer_scene_units",
        "layer_thickness_scene_units": layer_scene,
        "material_reference_layer_um": args.material_reference_layer_um,
        "material_reference_layer_scene_units": material_layer_scene,
        "volume_boundary_bsdf": "dielectric" if args.boundary_ior is not None else "null",
        "volume_boundary_ior": args.boundary_ior,
        "volume_boundary_shape": args.boundary_shape,
    }
    return grid, material_layer_scene, metadata


def validate_batch_layouts(layouts: list, paths: list[Path]) -> None:
    """Require every batched view to share volume and illumination settings."""
    reference = layouts[0]
    vector_fields = ("volume_center", "volume_rotation_degrees_xyz", "area_light_size")
    if not reference.camera_light:
        vector_fields += ("area_light_position", "area_light_target", "area_light_up")
    scalar_fields = ("environment_d65_scale", "area_light_d65_scale")
    for layout, path in zip(layouts[1:], paths[1:], strict=True):
        if layout.camera_light != reference.camera_light:
            raise ValueError(f"{path}: cannot mix camera lights and fixed lighting")
        for field in vector_fields:
            expected = getattr(reference, field)
            observed = getattr(layout, field)
            if (expected is None) != (observed is None) or (
                expected is not None
                and not np.allclose(expected, observed, rtol=0.0, atol=1e-7)
            ):
                raise ValueError(
                    f"{path}: batched scene layouts may differ only in camera; "
                    f"{field} does not match the first layout"
                )
        for field in scalar_fields:
            if not math.isclose(
                float(getattr(reference, field)),
                float(getattr(layout, field)),
                rel_tol=0.0,
                abs_tol=1e-7,
            ):
                raise ValueError(
                    f"{path}: batched scene layouts may differ only in camera; "
                    f"{field} does not match the first layout"
                )


def camera_metadata(layout) -> dict[str, object]:
    return {
        "position_largest_extent": list(layout.camera_position),
        "target_largest_extent": list(layout.camera_target),
        "up": list(layout.camera_up),
        "fov_degrees": float(layout.camera_fov_degrees),
    }


def perspective_description(
    args: argparse.Namespace,
    layout,
    largest_extent: float,
) -> dict[str, object]:
    return {
        "type": "perspective",
        "fov": layout.camera_fov_degrees,
        "to_world": mi.ScalarTransform4f().look_at(
            origin=(
                np.asarray(layout.camera_position) * largest_extent
            ).tolist(),
            target=(
                np.asarray(layout.camera_target) * largest_extent
            ).tolist(),
            up=list(layout.camera_up),
        ),
        "sampler": {"type": SAMPLER_TYPE},
        "film": film_description(args, args.width),
    }


def film_description(args: argparse.Namespace, width: int) -> dict[str, object]:
    return {
        "type": "hdrfilm",
        "width": width,
        "height": args.height,
        "file_format": "openexr",
        "pixel_format": "luminance",
        "component_format": "float32",
        "rfilter": {"type": "box"},
    }


def render_mono_bands(
    args: argparse.Namespace,
    grid: PackedMaterialGrid,
    layer_scene: float,
    materials: list[Material],
    layouts: list,
    largest_extent: float,
    band_indices: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    view_count = len(layouts)
    sensors = [mi.load_dict(perspective_description(args, layout, largest_extent)) for layout in layouts]
    wavelengths = materials[0].wavelengths_nm
    if band_indices is None:
        band_indices = tuple(range(len(wavelengths)))
    radiance = np.empty(
        (view_count, args.height, args.width, len(band_indices)),
        dtype=np.float32,
    )
    band_records: list[dict[str, object]] = []

    trace = trace_dielectric_band if args.boundary_ior is not None else trace_band
    for slot, band_index in enumerate(band_indices):
        wavelength = wavelengths[band_index]
        band_started = time.perf_counter()
        band_args = args
        if args.material_settings:
            band_args = argparse.Namespace(**vars(args))
            band_args.boundary_ior = args.boundary_ior[band_index]
        for view, (layout, sensor) in enumerate(zip(layouts, sensors, strict=True)):
            array = trace(
                band_args, grid, layer_scene, materials, band_index, layout, sensor,
                largest_extent, float(D65_BAND_AVERAGES[band_index]), args.hg_g,
            )
            expected = (args.height, args.width)
            if array.shape != expected or not np.all(np.isfinite(array)):
                raise RuntimeError(f"{wavelength:g} nm: invalid image, expected {expected}")
            radiance[view, ..., slot] = array
        elapsed = time.perf_counter() - band_started
        band_records.append(
            {
                "band_index": band_index,
                "wavelength_nm": float(wavelength),
                "boundary_ior": band_args.boundary_ior,
                "d65_band_average": float(D65_BAND_AVERAGES[band_index]),
                "render_seconds": elapsed,
                "rendered_view_count": view_count,
                "seed": args.seed,
            }
        )
        print(
            f"band {band_index + 1:02d}/31 {wavelength:3.0f} nm | "
            f"views {view_count}, calls {view_count} | seed {args.seed} | "
            f"spp{args.spp} | {elapsed:.2f}s",
            flush=True,
        )
    return radiance, band_records


def integrator_name(args, layout):
    return "backward" if args.boundary_ior is not None else layout.integrator


def save_results(
    output: Path,
    wavelengths: np.ndarray,
    radiance: np.ndarray,
    xyz: np.ndarray,
    linear_srgb: np.ndarray,
    display_srgb: np.ndarray,
    camera: dict[str, object],
    args: argparse.Namespace,
    scene_config: Path,
    batch_view_index: int,
    batch_view_count: int,
    layout,
    lighting: dict,
) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    mi.Bitmap(np.ascontiguousarray(linear_srgb.astype(np.float32))).write(
        str(output / "linear_rgb.exr")
    )
    png = output / "rgb.png"
    Image.fromarray(
        np.rint(np.clip(display_srgb, 0.0, 1.0) * 255.0).astype(np.uint8),
        mode="RGB",
    ).save(png)
    np.savez_compressed(
        output / "spectral_rgb.npz",
        wavelengths_nm=wavelengths.astype(np.float32),
        radiance=radiance.astype(np.float32),
        xyz=xyz.astype(np.float32),
        linear_srgb=linear_srgb.astype(np.float32),
        srgb=display_srgb.astype(np.float32),
    )
    metadata = {
        **camera,
        "variant": VARIANT,
        "light": layout.light,
        "integrator": integrator_name(args, layout),
        "volume_boundary_ior": args.boundary_ior,
        "volume_boundary_shape": args.boundary_shape,
        "sampler": SAMPLER_TYPE,
        "sensor": "perspective",
        "lighting": lighting,
        "scene_config": str(scene_config),
        "batch_view_index": batch_view_index,
        "batch_view_count": batch_view_count,
        "fixed_wavelength_count": len(wavelengths),
        "render_count_per_band": 1 + len(args.spp_checkpoints or []),
        "seed": args.seed,
        "spp": args.spp,
        "hide_emitters": True,
        "aggregation": "none",
    }
    if args.spp_checkpoints:
        metadata.update(checkpoint_metadata(args))
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return png


def checkpoint_metadata(args: argparse.Namespace) -> dict:
    return {
        "aggregation": "spp_weighted_mean",
        "spp_checkpoints": args.spp_checkpoints,
        "spp_batches": sample_batches(args),
    }


def make_view_names(paths: list[Path]) -> list[str]:
    if len(paths) == 1:
        return ["view_00"]
    names = [path.stem or f"view_{index:02d}" for index, path in enumerate(paths)]
    if len(names) != len(set(names)):
        raise ValueError("batched scene configuration filenames must be unique")
    return names


def render_spectrum(
    args: argparse.Namespace,
    band_indices: tuple[int, ...] | None = None,
    *,
    save_rgb=None,
) -> tuple[np.ndarray, dict]:
    if mi.variant() != VARIANT:
        raise RuntimeError(f"expected Mitsuba variant {VARIANT}, got {mi.variant()}")

    scene_paths = [path.resolve() for path in args.scene_configs]
    layouts = [load_scene_layout(path) for path in scene_paths]
    if args.camera_light:
        layouts = [with_camera_light(layout) for layout in layouts]
    layouts = [resolve_lighting(layout, args.light) for layout in layouts]
    validate_batch_layouts(layouts, scene_paths)
    view_names = make_view_names(scene_paths)
    view_count = len(layouts)
    layout = layouts[0]

    material_map = load_material_map(args.material_map)
    packed, shape_zyx, observed = load_packed_voxels(
        args.voxel_npz, set(material_map.values())
    )
    materials = load_materials(
        args.material_dir, {name: index for name, index in material_map.items() if index in observed}
    )
    if args.boundary_ior is not None:
        validate_shell(packed, shape_zyx, material_map.get("air"), args.boundary_shape)
    grid, layer_scene, geometry = prepare_geometry(
        args, packed, shape_zyx, layout
    )
    del packed

    largest_extent = float(geometry["largest_extent_scene_units"])
    if args.boundary_ior is not None:
        for item in layouts:
            validate_camera(grid, item, largest_extent, args.boundary_shape)
    cameras = [camera_metadata(item) for item in layouts]
    batch_count = 1 + len(args.spp_checkpoints or [])
    print(
        f"Mitsuba {mi.__version__}, variant={mi.variant()}, "
        f"light={layout.light}, integrator={integrator_name(args, layout)}, views={view_count}, "
        f"{len(D65_BAND_AVERAGES) if band_indices is None else len(band_indices)} mono bands, "
        f"{batch_count} SPP batch(es) per band, "
        f"seed={args.seed}, spp={args.spp}", flush=True,
    )

    def render_batch(batch_args):
        return render_mono_bands(
            batch_args, grid, layer_scene, materials, layouts,
            largest_extent, band_indices,
        )

    wavelengths = materials[0].wavelengths_nm
    # Use unit D65 as the display reference when only the area light is on.
    reference_white = D65_BAND_AVERAGES * (layout.environment_d65_scale or 1.0)
    if args.spp_checkpoints:
        if save_rgb is None:
            raise ValueError("SPP checkpoints require a linear RGB writer")
        # Project unit spectra using all 31 wavelengths before selecting this
        # worker's rows: trapezoidal integration on a subset would be wrong.
        basis = spectral_radiance_to_xyz(wavelengths, np.eye(len(wavelengths)), reference_white)
        weights = xyz_array_to_srgb(basis, apply_encoding=False, clip=False)
        if band_indices is not None:
            weights = weights[list(band_indices)]
        radiance, band_records = render_progressive(args, render_batch, weights, save_rgb)
    else:
        radiance, band_records = render_batch(args)
    return radiance, {
        "scene_paths": scene_paths,
        "layouts": layouts,
        "view_names": view_names,
        "cameras": cameras,
        "geometry": geometry,
        "wavelengths": wavelengths,
        "reference_white": reference_white,
        "bands": band_records,
    }


def write_render_results(
    args: argparse.Namespace, radiance: np.ndarray, run: dict, started: float,
    extra_metadata: dict | None = None,
) -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene_paths = run["scene_paths"]
    view_names = run["view_names"]
    cameras = run["cameras"]
    view_count = len(view_names)
    wavelengths = run["wavelengths"]
    reference_white = run["reference_white"]
    xyz = spectral_radiance_to_xyz(wavelengths, radiance, reference_white)
    linear_srgb = xyz_array_to_srgb(xyz, apply_encoding=False, clip=False)
    # With one lamp and no environment, radiance is linear in lamp power.
    # Meter after merging GPUs so every wavelength gets the same gain.
    lighting = []
    for i, layout in enumerate(run["layouts"]):
        info = {
            "environment_scale": layout.environment_d65_scale,
            "camera_light": layout.camera_light,
            "position": layout.area_light_position,
            "target": layout.area_light_target,
            "up": layout.area_light_up,
            "size": layout.area_light_size,
            "base_scale": layout.area_light_d65_scale,
            "auto_meter": layout.auto_meter and not args.no_auto_meter,
            "gain": 1.0,
        }
        if layout.light == "area" and args.boundary_ior is None:
            info["emission_sampling"] = "box"
        if info["auto_meter"]:
            info.update(meter_light(xyz[i], linear_srgb[i]))
            gain = info["gain"]
            radiance[i] *= gain
            xyz[i] *= gain
            linear_srgb[i] *= gain
        info["effective_scale"] = info["base_scale"] * info["gain"]
        if info["auto_meter"]:
            print(f'{view_names[i]}: auto meter {info["gain"]:.4g}x, '
                  f'area light scale {info["effective_scale"]:.5g}')
        lighting.append(info)
    display_srgb = xyz_array_to_srgb(xyz, apply_encoding=True, clip=True)

    view_outputs: dict[str, dict[str, str]] = {}
    png_paths: list[Path] = []
    for view_index, (view_name, scene_path, camera) in enumerate(
        zip(view_names, scene_paths, cameras, strict=True)
    ):
        view_output = output if view_count == 1 else output / view_name
        view_output.mkdir(parents=True, exist_ok=True)
        for spp in args.spp_checkpoints or ():
            rgb = merge_checkpoint(
                run["checkpoint_workers"], spp, view_index,
                linear_srgb[view_index].shape, lighting[view_index]["gain"],
            )
            folder = view_output / f"spp_{spp:03d}"
            folder.mkdir(exist_ok=True)
            mi.Bitmap(rgb).write(str(folder / "linear_rgb.exr"))
        mono_path = view_output / "mono31_single_seed.npz"
        np.savez_compressed(
            mono_path,
            wavelengths_nm=wavelengths.astype(np.float32),
            radiance=radiance[view_index],
            reference_white=reference_white.astype(np.float32),
            xyz=xyz[view_index].astype(np.float32),
            linear_srgb=linear_srgb[view_index].astype(np.float32),
            srgb=display_srgb[view_index].astype(np.float32),
            camera_position=np.asarray(
                camera["position_largest_extent"], dtype=np.float32
            ),
        )
        png = save_results(
            view_output,
            wavelengths,
            radiance[view_index],
            xyz[view_index],
            linear_srgb[view_index],
            display_srgb[view_index],
            camera,
            args,
            scene_path,
            view_index,
            view_count,
            run["layouts"][view_index],
            lighting[view_index],
        )
        png_paths.append(png)
        view_outputs[view_name] = {
            "scene_config": str(scene_path),
            "output_dir": str(view_output),
            "rgb_png": str(png),
            "mono31_npz": str(mono_path),
        }

    calls = view_count * (1 + len(args.spp_checkpoints or []))
    layout = run["layouts"][0]  # Batch validation requires the same light for every view.
    forward = integrator_name(args, layout) == "forward"
    experiment = "Forward volume light tracing" if forward else "Backward volume camera tracing"
    summary = {
        "experiment": f"{experiment}, single random seed, mono bands",
        "lighting_per_view": lighting,
        "source_voxel": str(args.voxel_npz.resolve()),
        "scene_config": str(scene_paths[0]),
        "scene_configs": [str(path) for path in scene_paths],
        "mitsuba_version": mi.__version__,
        "variant": VARIANT,
        "light": layout.light,
        "integrator": integrator_name(args, layout),
        "sensor": "perspective",
        "sampler": SAMPLER_TYPE,
        "camera_source": "scene_config",
        "view_count": view_count,
        "mitsuba_render_calls_per_band": 0,
        "render_count_per_band": calls,
        "seed": args.seed,
        "spp": args.spp,
        "aggregation": "none",
        "max_depth": args.max_depth,
        "hide_emitters": True,
        "phase_function": "hg",
        "g": args.hg_g,
        "material_settings": str(args.material_settings.resolve()) if args.material_settings else None,
        "width": args.width,
        "height": args.height,
        "geometry": run["geometry"],
        "camera": cameras[0],
        "cameras": cameras,
        "views": view_outputs,
        "bands": run["bands"],
        "rgb_png": str(png_paths[0]),
        "rgb_pngs": [str(path) for path in png_paths],
    }
    if args.spp_checkpoints:
        summary.update(checkpoint_metadata(args))
        summary["experiment"] = f"{experiment}, progressive SPP, mono bands"
    if forward:
        summary["emitted_paths_per_view_per_band"] = args.width * args.height * args.spp
        summary["sensor_connection"] = "pinhole, delta-tracked transmittance"
    else:
        summary["camera_paths_per_view_per_band"] = args.width * args.height * args.spp
        summary["light_connection"] = (
            "camera paths, Woodcock endpoint changes, voxel face normals, sampled internal Fresnel"
            if args.boundary_shape == "voxel" else
            "camera paths, split Fresnel reflection and transmission, HG continuation"
            if args.boundary_ior is not None else "next-event estimation, delta-tracked transmittance"
        )
    if extra_metadata is not None:
        summary.update(extra_metadata)
    if view_count > 1:
        contact_sheet = output / "contact_sheet.png"
        save_contact_sheet(contact_sheet, list(zip(view_names, png_paths, strict=True)))
        summary["contact_sheet_png"] = str(contact_sheet)
    elapsed_seconds = time.perf_counter() - started
    summary["elapsed_seconds"] = elapsed_seconds
    (output / "run_metadata.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Done: rendered {view_count} view(s) with {len(wavelengths) * calls} "
        f"mono-band calls in {elapsed_seconds:.2f} s (total wall time) into {output}",
        flush=True,
    )
