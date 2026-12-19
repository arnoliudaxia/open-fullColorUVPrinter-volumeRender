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
from Render.metering import meter_light  # noqa: E402
from Render.volume_paths import trace_band  # noqa: E402
from Render.scene_layout import (  # noqa: E402
    euler_rotation_matrix_xyz,
    load_scene_layout,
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
        bounding_box_min_xyz: tuple[float, float, float],
        bounding_box_max_xyz: tuple[float, float, float],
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
        inverse = np.asarray(to_world.inverse().matrix, dtype=np.float64)
        self.to_local_rows = tuple(
            tuple(float(value) for value in inverse[row, :4]) for row in range(3)
        )
        self.bounding_box = mi.ScalarBoundingBox3f(
            mi.ScalarPoint3f(bounding_box_min_xyz),
            mi.ScalarPoint3f(bounding_box_max_xyz),
        )

    def voxel_coordinates(
        self,
        point: mi.Point3f,
        active: mi.Bool | bool = True,
    ) -> tuple[mi.UInt32, mi.UInt32, mi.UInt32]:
        row_x, row_y, row_z = self.to_local_rows
        local = mi.Point3f(
            row_x[0] * point.x
            + row_x[1] * point.y
            + row_x[2] * point.z
            + row_x[3],
            row_y[0] * point.x
            + row_y[1] * point.y
            + row_y[2] * point.z
            + row_y[3],
            row_z[0] * point.x
            + row_z[1] * point.y
            + row_z[2] * point.z
            + row_z[3],
        )
        return self.local_voxel_coordinates(local)

    def local_voxel_coordinates(
        self, local: mi.Point3f,
    ) -> tuple[mi.UInt32, mi.UInt32, mi.UInt32]:
        ix = mi.UInt32(dr.clip(dr.floor(local.x * self.nx), 0, self.nx - 1))
        iy = mi.UInt32(dr.clip(dr.floor(local.y * self.ny), 0, self.ny - 1))
        iz = mi.UInt32(dr.clip(dr.floor(local.z * self.nz), 0, self.nz - 1))
        return ix, iy, iz

    def lookup(
        self,
        point: mi.Point3f,
        active: mi.Bool | bool = True,
    ) -> mi.UInt32:
        return self.lookup_indices(*self.voxel_coordinates(point, active), active)

    def lookup_indices(
        self, ix: mi.UInt32, iy: mi.UInt32, iz: mi.UInt32, active: mi.Bool | bool,
    ) -> mi.UInt32:
        offset = (iz * self.ny + iy) * self.packed_x + (ix >> 1)
        packed_value = mi.UInt32(
            dr.gather(mi.UInt8, self.data, offset, active)
        )
        return (packed_value >> ((ix & 1) * 4)) & 0x0F


class IndexedScalarVolume(mi.Volume):
    """Map packed material indices to one scalar value at a fixed wavelength."""

    def __init__(
        self,
        grid: PackedMaterialGrid,
        values_by_index: np.ndarray,
        maximum: float,
        name: str,
    ) -> None:
        properties = mi.Properties()
        properties["to_world"] = grid.to_world
        super().__init__(properties)
        values = np.asarray(values_by_index, dtype=np.float32)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("values_by_index must be a non-empty vector")
        self.grid = grid
        self.values = mi.Float(values)
        dr.eval(self.values)
        dr.make_opaque(self.values)
        self.maximum = float(maximum)
        self.name = name

    def eval(
        self,
        interaction: mi.Interaction3f,
        active: mi.Bool | bool = True,
    ) -> mi.Spectrum:
        index = self.grid.lookup(interaction.p, active)
        return dr.gather(mi.Float, self.values, index, active)

    def max(self) -> float:
        return self.maximum

    def bbox(self) -> mi.ScalarBoundingBox3f:
        return self.grid.bounding_box

    def resolution(self) -> mi.ScalarVector3i:
        return mi.ScalarVector3i(self.grid.nx, self.grid.ny, self.grid.nz)

    def channel_count(self) -> int:
        return 0

    def to_string(self) -> str:
        return f"IndexedScalarVolume[{self.name}]"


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
    parser.add_argument(
        "--camera-light", action="store_true",
        help="Replace scene lighting with the default auto-metered camera light",
    )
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
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument(
        "--spp", type=int, default=64,
        help="Samples per pixel per wavelength; any positive integer (default: %(default)s)",
    )
    parser.add_argument(
        "--spp-checkpoints", type=int, nargs="+", metavar="N",
        help="Optional cumulative SPP levels (1..--spp); save only linear RGB EXR at intermediate levels",
    )
    parser.add_argument(
        "--integrator", choices=("prbvolpath", "forward", "backward"), default="prbvolpath",
        help="Mitsuba PRBVolPath (default), or custom light (forward) / camera (backward) paths",
    )
    parser.add_argument("--max-depth", type=int, default=12)
    parser.add_argument(
        "--boundary-ior", type=float,
        help="Smooth dielectric on the entire voxel box, e.g. 1.5 (outside IOR 1; default: null)",
    )
    parser.add_argument(
        "--hide-emitters",
        action="store_true",
        help=(
            "Hide emitters from directly visible camera rays while retaining "
            "their illumination of the voxel volume."
        ),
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
    if args.boundary_ior is not None and (
        not math.isfinite(args.boundary_ior) or args.boundary_ior <= 1.0
    ):
        parser.error("--boundary-ior must be finite and greater than 1")
    if args.integrator != "prbvolpath" and (args.boundary_ior is not None or not args.hide_emitters):
        parser.error(f"{args.integrator} requires --hide-emitters and a null boundary (omit --boundary-ior)")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    try:
        args.spp_checkpoints = intermediate_spp(args.spp_checkpoints, args.spp)
    except ValueError as exc:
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


def boundary_bsdf(ior: float | None) -> dict:
    """The box separates the bulk medium from air, not individual voxel pairs."""
    if ior is None:
        return {"type": "null"}
    return {"type": "dielectric", "int_ior": ior, "ext_ior": 1.0}


def prepare_geometry(
    args: argparse.Namespace,
    packed: np.ndarray,
    shape_zyx: tuple[int, int, int],
    layout,
) -> tuple[
    PackedMaterialGrid,
    mi.ScalarTransform4f,
    float,
    dict[str, object],
]:
    nz, ny, nx = shape_zyx
    x_pitch_mm = 25.4 / args.x_dpi
    y_pitch_mm = 25.4 / args.y_dpi
    z_pitch_mm = args.layer_thickness_um / 1000.0
    extent_mm_xyz = [nx * x_pitch_mm, ny * y_pitch_mm, nz * z_pitch_mm]
    extent_xyz = np.asarray(extent_mm_xyz) * args.scene_units_per_mm
    largest_extent = float(extent_xyz.max())
    center = np.asarray(layout.volume_center, dtype=np.float64) * largest_extent
    rotation_degrees = layout.volume_rotation_degrees_xyz
    rotation_matrix = np.asarray(
        euler_rotation_matrix_xyz(rotation_degrees),
        dtype=np.float64,
    )
    local_corners = (
        np.asarray(
            [
                [sx, sy, sz]
                for sx in (-0.5, 0.5)
                for sy in (-0.5, 0.5)
                for sz in (-0.5, 0.5)
            ]
        )
        * extent_xyz
    )
    world_corners = local_corners @ rotation_matrix.T + center
    box_min = world_corners.min(axis=0)
    box_max = world_corners.max(axis=0)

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
    boundary_to_world = (
        transform().translate(center.tolist())
        @ rotation
        @ transform().scale((0.5 * extent_xyz).tolist())
    )
    grid = PackedMaterialGrid(
        packed,
        shape_zyx,
        unit_volume_to_world,
        tuple(float(value) for value in box_min),
        tuple(float(value) for value in box_max),
    )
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
        "volume_boundary_bsdf": boundary_bsdf(args.boundary_ior)["type"],
        "volume_boundary_ior": args.boundary_ior,
    }
    return grid, boundary_to_world, material_layer_scene, metadata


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
        # BatchSensor overrides these, but specifying them prevents each child
        # from constructing a default RGB film in the monochrome variant.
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


def make_sensor(
    args: argparse.Namespace,
    layouts: list,
    largest_extent: float,
) -> mi.Sensor:
    if len(layouts) == 1:
        description = perspective_description(
            args, layouts[0], largest_extent
        )
    else:
        description = {
            "type": "batch",
            "sampler": {"type": SAMPLER_TYPE},
            # The batch sensor concatenates equal-width views horizontally.
            "film": film_description(args, args.width * len(layouts)),
        }
        for view_index, layout in enumerate(layouts):
            description[f"sensor_{view_index:03d}"] = perspective_description(
                args, layout, largest_extent
            )
    return mi.load_dict(description)


def build_band_scene(
    args: argparse.Namespace,
    grid: PackedMaterialGrid,
    boundary_to_world: mi.ScalarTransform4f,
    layer_scene: float,
    materials: list[Material],
    band_index: int,
    environment_scale: float,
    layout,
    largest_extent: float,
) -> mi.Scene:
    # A shared mapping may have unused indices between materials in this volume.
    sigma_t = np.zeros(materials[-1].index + 1, dtype=np.float32)
    albedo = np.zeros_like(sigma_t)
    for material in materials:
        sigma_t[material.index] = material.sigma_t_per_layer[band_index] / layer_scene
        albedo[material.index] = material.albedo[band_index]
    sigma_volume = IndexedScalarVolume(
        grid,
        sigma_t,
        float(sigma_t.max()),
        f"sigma_t_band_{band_index:02d}",
    )
    albedo_volume = IndexedScalarVolume(
        grid,
        albedo,
        1.0,
        f"albedo_band_{band_index:02d}",
    )
    scene_dict = {
            "type": "scene",
            "integrator": {
                "type": "prbvolpath",
                "max_depth": args.max_depth,
                "rr_depth": 5,
                "hide_emitters": args.hide_emitters,
            },
            "environment": {
                "type": "constant",
                "radiance": float(
                    D65_BAND_AVERAGES[band_index] * environment_scale
                ),
            },
            "voxel_volume": {
                "type": "cube",
                "to_world": boundary_to_world,
                "bsdf": boundary_bsdf(args.boundary_ior),
                "interior": {
                    "type": "heterogeneous",
                    "sigma_t": sigma_volume,
                    "albedo": albedo_volume,
                    "phase": {"type": "hg", "g": HG_G},
                },
            },
        }
    if layout.area_light_position is not None:
        light_size = np.asarray(layout.area_light_size, dtype=np.float64)
        scene_dict["area_light"] = {
            "type": "rectangle",
            "to_world": (
                mi.ScalarTransform4f().look_at(
                    origin=(
                        np.asarray(layout.area_light_position) * largest_extent
                    ).tolist(),
                    target=(
                        np.asarray(layout.area_light_target) * largest_extent
                    ).tolist(),
                    up=list(layout.area_light_up),
                )
                @ mi.ScalarTransform4f().scale(
                    [
                        0.5 * light_size[0] * largest_extent,
                        0.5 * light_size[1] * largest_extent,
                        1.0,
                    ]
                )
            ),
            "emitter": {
                "type": "area",
                "radiance": float(
                    D65_BAND_AVERAGES[band_index]
                    * layout.area_light_d65_scale
                ),
            },
        }
    return mi.load_dict(scene_dict)


def render_mono_bands(
    args: argparse.Namespace,
    grid: PackedMaterialGrid,
    boundary_to_world: mi.ScalarTransform4f,
    layer_scene: float,
    materials: list[Material],
    layouts: list,
    largest_extent: float,
    band_indices: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    # A batch sensor can only see one shared scene. Moving the lamp requires
    # distinct scenes, but all views can still share the GPU voxel grid.
    view_count = len(layouts)
    separate = layouts[0].camera_light or args.integrator != "prbvolpath"
    groups = [[layout] for layout in layouts] if separate else [layouts]
    sensors = [make_sensor(args, group, largest_extent) for group in groups]
    wavelengths = materials[0].wavelengths_nm
    if band_indices is None:
        band_indices = tuple(range(len(wavelengths)))
    radiance = np.empty(
        (view_count, args.height, args.width, len(band_indices)),
        dtype=np.float32,
    )
    band_records: list[dict[str, object]] = []

    for slot, band_index in enumerate(band_indices):
        wavelength = wavelengths[band_index]
        band_started = time.perf_counter()
        for start, (group, sensor) in enumerate(zip(groups, sensors, strict=True)):
            layout = group[0]
            if args.integrator != "prbvolpath":
                array = trace_band(
                    args, grid, layer_scene, materials, band_index, layout, sensor,
                    largest_extent, float(D65_BAND_AVERAGES[band_index]), HG_G,
                )
            else:
                scene = build_band_scene(
                    args, grid, boundary_to_world, layer_scene, materials,
                    band_index, layout.environment_d65_scale, layout, largest_extent,
                )
                image = mi.render(scene, sensor=sensor, spp=args.spp, seed=args.seed)
                dr.eval(image)
                array = np.asarray(image, dtype=np.float32)
                del image, scene
            if array.ndim == 3 and array.shape[-1] == 1:
                array = array[..., 0]
            expected = (args.height, args.width * len(group))
            if array.shape != expected or not np.all(np.isfinite(array)):
                raise RuntimeError(f"{wavelength:g} nm: invalid image, expected {expected}")
            # BatchSensor concatenates the sub-sensor films horizontally.
            radiance[start:start + len(group), ..., slot] = np.transpose(
                array.reshape(args.height, len(group), args.width), (1, 0, 2)
            )
        elapsed = time.perf_counter() - band_started
        band_records.append(
            {
                "band_index": band_index,
                "wavelength_nm": float(wavelength),
                "d65_band_average": float(D65_BAND_AVERAGES[band_index]),
                "render_seconds": elapsed,
                "rendered_view_count": view_count,
                "seed": args.seed,
            }
        )
        print(
            f"band {band_index + 1:02d}/31 {wavelength:3.0f} nm | "
            f"views {view_count}, calls {len(groups)} | seed {args.seed} | "
            f"spp{args.spp} | {elapsed:.2f}s",
            flush=True,
        )
    return radiance, band_records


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
    sensor_type: str,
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
        "integrator": args.integrator,
        "sampler": SAMPLER_TYPE,
        "sensor": sensor_type,
        "lighting": lighting,
        "scene_config": str(scene_config),
        "batch_view_index": batch_view_index,
        "batch_view_count": batch_view_count,
        "fixed_wavelength_count": len(wavelengths),
        "render_count_per_band": 1 + len(args.spp_checkpoints or []),
        "seed": args.seed,
        "spp": args.spp,
        "hide_emitters": args.hide_emitters,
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
    if args.integrator != "prbvolpath" and any(
        item.area_light_position is not None and item.environment_d65_scale for item in layouts
    ):
        raise ValueError(f"{args.integrator} supports a single rectangle or constant environment, not both")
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
    grid, boundary_to_world, layer_scene, geometry = prepare_geometry(
        args, packed, shape_zyx, layout
    )
    del packed

    largest_extent = float(geometry["largest_extent_scene_units"])
    cameras = [camera_metadata(item) for item in layouts]
    batch = view_count > 1 and not layout.camera_light and args.integrator == "prbvolpath"
    sensor_type = "batch" if batch else "perspective"
    batch_count = 1 + len(args.spp_checkpoints or [])
    print(
        f"Mitsuba {mi.__version__}, variant={mi.variant()}, "
        f"integrator={args.integrator}, sensor={sensor_type}, views={view_count}, "
        f"{len(D65_BAND_AVERAGES) if band_indices is None else len(band_indices)} mono bands, "
        f"{batch_count} SPP batch(es) per band, "
        f"seed={args.seed}, spp={args.spp}", flush=True,
    )

    def render_batch(batch_args):
        return render_mono_bands(
            batch_args, grid, boundary_to_world, layer_scene, materials, layouts,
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
        "sensor_type": sensor_type,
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
        if args.integrator == "forward":
            info["emission_sampling"] = "box" if layout.area_light_position is not None else "environment"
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
            run["sensor_type"],
            lighting[view_index],
        )
        png_paths.append(png)
        view_outputs[view_name] = {
            "scene_config": str(scene_path),
            "output_dir": str(view_output),
            "rgb_png": str(png),
            "mono31_npz": str(mono_path),
        }

    calls = (1 if run["sensor_type"] == "batch" else view_count) * (1 + len(args.spp_checkpoints or []))
    experiment = {
        "prbvolpath": "PRBVolPath",
        "forward": "Forward volume light tracing",
        "backward": "Backward volume camera tracing",
    }[args.integrator]
    summary = {
        "experiment": f"{experiment}, single random seed, mono bands",
        "lighting_per_view": lighting,
        "source_voxel": str(args.voxel_npz.resolve()),
        "scene_config": str(scene_paths[0]),
        "scene_configs": [str(path) for path in scene_paths],
        "mitsuba_version": mi.__version__,
        "variant": VARIANT,
        "integrator": args.integrator,
        "sensor": run["sensor_type"],
        "sampler": SAMPLER_TYPE,
        "camera_source": "scene_config",
        "view_count": view_count,
        "mitsuba_render_calls_per_band": calls if args.integrator == "prbvolpath" else 0,
        "render_count_per_band": calls,
        "seed": args.seed,
        "spp": args.spp,
        "aggregation": "none",
        "max_depth": args.max_depth,
        "hide_emitters": args.hide_emitters,
        "phase_function": "hg",
        "g": HG_G,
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
    if args.integrator == "forward":
        summary["emitted_paths_per_view_per_band"] = args.width * args.height * args.spp
        summary["sensor_connection"] = "pinhole, delta-tracked transmittance"
    elif args.integrator == "backward":
        summary["camera_paths_per_view_per_band"] = args.width * args.height * args.spp
        summary["light_connection"] = "next-event estimation, delta-tracked transmittance"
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
