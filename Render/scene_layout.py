"""Shared schema and validation for spectral voxel scene layout files."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence


SCHEMA_VERSION = 1
COORDINATE_SPACE = "largest_extent"


@dataclass(frozen=True)
class SceneLayout:
    volume_center: tuple[float, float, float]
    volume_rotation_degrees_xyz: tuple[float, float, float]
    camera_position: tuple[float, float, float]
    camera_target: tuple[float, float, float]
    camera_up: tuple[float, float, float]
    camera_fov_degrees: float
    environment_d65_scale: float
    area_light_position: tuple[float, float, float] | None = None
    area_light_target: tuple[float, float, float] | None = None
    area_light_up: tuple[float, float, float] | None = None
    area_light_size: tuple[float, float] | None = None
    area_light_d65_scale: float = 0.0
    camera_light: bool = False
    auto_meter: bool = False
    camera_aspect_ratio: str | None = None

    def __post_init__(self) -> None:
        # Recompute the pose even when a caller moves the camera with replace().
        if self.camera_light:
            position = tuple(
                p + 0.1 * (p - t)
                for p, t in zip(self.camera_position, self.camera_target)
            )
            object.__setattr__(self, "area_light_position", position)
            object.__setattr__(self, "area_light_target", self.camera_target)
            object.__setattr__(self, "area_light_up", self.camera_up)

    @property
    def light(self) -> str:
        """Source used for tracing after resolving any command-line override."""
        return "area" if self.area_light_position is not None else "environment"

    @property
    def integrator(self) -> str:
        return "forward" if self.light == "area" else "backward"

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "coordinate_space": COORDINATE_SPACE,
            "volume": {
                "center": list(self.volume_center),
                "rotation_degrees_xyz": list(self.volume_rotation_degrees_xyz),
            },
            "camera": {
                "position": list(self.camera_position),
                "target": list(self.camera_target),
                "up": list(self.camera_up),
                "fov_degrees": self.camera_fov_degrees,
            },
            "environment": {
                "type": "constant_d65",
                "scale": self.environment_d65_scale,
            },
        }
        if self.camera_aspect_ratio is not None:
            result["camera"]["aspect_ratio"] = self.camera_aspect_ratio
        if self.camera_light:
            assert self.area_light_size is not None
            result["area_light"] = {
                "type": "camera_rectangle_d65",
                "size": list(self.area_light_size),
                "scale": self.area_light_d65_scale,
                "auto_meter": self.auto_meter,
            }
        elif self.area_light_position is not None:
            result["area_light"] = {
                "type": "rectangle_d65",
                "position": list(self.area_light_position),
                "target": list(self.area_light_target or self.volume_center),
                "up": list(self.area_light_up or self.camera_up),
                "size": list(self.area_light_size or (2.0, 2.0)),
                "scale": self.area_light_d65_scale,
            }
        return result


DEFAULT_SCENE_LAYOUT = SceneLayout(
    volume_center=(0.0, 0.0, 0.0),
    volume_rotation_degrees_xyz=(0.0, -180.0, 0.0),
    camera_position=(1.4, -1.7, 1.2),
    camera_target=(0.0, 0.0, 0.0),
    camera_up=(0.0, 0.0, 1.0),
    camera_fov_degrees=35.0,
    environment_d65_scale=0.0,
    area_light_size=(3.0, 3.0),
    area_light_d65_scale=5.0,
    camera_light=True,
    auto_meter=True,
)


def with_camera_light(layout: SceneLayout) -> SceneLayout:
    """Replace all illumination with the default camera-mounted D65 light."""
    return replace(
        layout,
        environment_d65_scale=0.0,
        area_light_size=DEFAULT_SCENE_LAYOUT.area_light_size,
        area_light_d65_scale=DEFAULT_SCENE_LAYOUT.area_light_d65_scale,
        camera_light=True,
        auto_meter=True,
    )


def resolve_lighting(layout: SceneLayout, light: str | None) -> SceneLayout:
    """Select one active source, preserving its configured intensity and pose."""
    has_area = layout.area_light_position is not None and layout.area_light_d65_scale > 0
    if light is None:
        if has_area and layout.environment_d65_scale > 0:
            raise ValueError("Mixed lighting is unsupported; select --light environment or --light area")
        if has_area or layout.area_light_position is None:
            return layout
        # An explicitly disabled fixed rectangle must not select forward tracing.
        scale = layout.environment_d65_scale
    elif light == "area":
        if has_area:
            return replace(layout, environment_d65_scale=0.0)
        return with_camera_light(layout)
    elif light == "environment":
        scale = layout.environment_d65_scale or 1.0
    else:
        raise ValueError(f"Unknown light: {light}")
    return replace(
        layout, environment_d65_scale=scale, camera_light=False, auto_meter=False,
        area_light_position=None, area_light_target=None, area_light_up=None,
        area_light_size=None, area_light_d65_scale=0.0,
    )


def _vector3(value: object, label: str) -> tuple[float, float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be an array of three numbers")
    if len(value) != 3:
        raise ValueError(f"{label} must contain exactly three numbers")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{label} must contain only finite numbers")
    return result  # type: ignore[return-value]


def _finite_float(value: object, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a number") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _vector2(value: object, label: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be an array of two numbers")
    if len(value) != 2:
        raise ValueError(f"{label} must contain exactly two numbers")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{label} must contain only finite numbers")
    return result  # type: ignore[return-value]


def euler_rotation_matrix_xyz(
    rotation_degrees_xyz: Sequence[float],
) -> tuple[tuple[float, float, float], ...]:
    """Return Rz @ Ry @ Rx for XYZ Euler angles in degrees."""
    rx, ry, rz = (math.radians(float(value)) for value in rotation_degrees_xyz)
    sx, cx = math.sin(rx), math.cos(rx)
    sy, cy = math.sin(ry), math.cos(ry)
    sz, cz = math.sin(rz), math.cos(rz)
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )


def validate_scene_layout(layout: SceneLayout) -> None:
    view = tuple(
        target - position
        for position, target in zip(layout.camera_position, layout.camera_target)
    )
    view_length = math.sqrt(sum(component * component for component in view))
    if view_length <= 1e-9:
        raise ValueError("camera.position and camera.target must differ")

    up_length = math.sqrt(sum(component * component for component in layout.camera_up))
    if up_length <= 1e-9:
        raise ValueError("camera.up must be non-zero")
    cross = (
        view[1] * layout.camera_up[2] - view[2] * layout.camera_up[1],
        view[2] * layout.camera_up[0] - view[0] * layout.camera_up[2],
        view[0] * layout.camera_up[1] - view[1] * layout.camera_up[0],
    )
    cross_length = math.sqrt(sum(component * component for component in cross))
    if cross_length <= 1e-9 * view_length * up_length:
        raise ValueError("camera.up must not be parallel to the viewing direction")
    if not 1.0 <= layout.camera_fov_degrees < 179.0:
        raise ValueError("camera.fov_degrees must be in [1, 179)")
    ratio = layout.camera_aspect_ratio
    if ratio is not None and (
        not isinstance(ratio, str) or not re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", ratio)
    ):
        raise ValueError("camera.aspect_ratio must be a positive integer ratio, e.g. '16:9'")
    if layout.camera_light:
        if layout.environment_d65_scale != 0.0:
            raise ValueError("environment.scale must be zero for camera_rectangle_d65")
        if not 0.0 < layout.area_light_d65_scale < math.inf:
            raise ValueError("area_light.scale must be positive for camera_rectangle_d65")
        if not isinstance(layout.auto_meter, bool):
            raise ValueError("area_light.auto_meter must be a boolean")
    if layout.environment_d65_scale < 0.0:
        raise ValueError("environment.scale must be non-negative")
    if layout.area_light_position is not None:
        assert layout.area_light_target is not None
        assert layout.area_light_up is not None
        assert layout.area_light_size is not None
        light_view = tuple(
            target - position
            for position, target in zip(
                layout.area_light_position, layout.area_light_target
            )
        )
        if math.sqrt(sum(value * value for value in light_view)) <= 1e-9:
            raise ValueError("area_light.position and area_light.target must differ")
        if any(size <= 0.0 for size in layout.area_light_size):
            raise ValueError("area_light.size values must be positive")
        if layout.area_light_d65_scale < 0.0:
            raise ValueError("area_light.scale must be non-negative")


def scene_layout_from_dict(data: object) -> SceneLayout:
    if not isinstance(data, dict):
        raise ValueError("scene configuration root must be an object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version must be {SCHEMA_VERSION}, got {data.get('schema_version')!r}"
        )
    if data.get("coordinate_space") != COORDINATE_SPACE:
        raise ValueError(
            f"coordinate_space must be {COORDINATE_SPACE!r}; coordinates are "
            "multiples of the largest voxel-volume extent"
        )
    volume = data.get("volume")
    camera = data.get("camera")
    environment = data.get("environment", {"type": "constant_d65", "scale": 0.0})
    area_light = data.get("area_light")
    if not isinstance(volume, dict):
        raise ValueError("volume must be an object")
    if not isinstance(camera, dict):
        raise ValueError("camera must be an object")
    if not isinstance(environment, dict):
        raise ValueError("environment must be an object")
    if environment.get("type") != "constant_d65":
        raise ValueError("environment.type must be 'constant_d65'")

    layout = SceneLayout(
        volume_center=_vector3(volume.get("center"), "volume.center"),
        volume_rotation_degrees_xyz=_vector3(
            volume.get("rotation_degrees_xyz", [0.0, -180.0, 0.0]),
            "volume.rotation_degrees_xyz",
        ),
        camera_position=_vector3(camera.get("position"), "camera.position"),
        camera_target=_vector3(camera.get("target"), "camera.target"),
        camera_up=_vector3(camera.get("up"), "camera.up"),
        camera_fov_degrees=_finite_float(
            camera.get("fov_degrees"), "camera.fov_degrees"
        ),
        camera_aspect_ratio=camera.get("aspect_ratio"),
        environment_d65_scale=_finite_float(
            environment.get("scale"), "environment.scale"
        ),
    )
    if "environment" not in data and "area_light" not in data:
        layout = with_camera_light(layout)
    elif area_light is not None:
        if not isinstance(area_light, dict):
            raise ValueError("area_light must be an object")
        if area_light.get("type") == "camera_rectangle_d65":
            layout = replace(
                layout,
                camera_light=True,
                auto_meter=area_light.get("auto_meter", True),
                area_light_size=_vector2(
                    area_light.get("size", DEFAULT_SCENE_LAYOUT.area_light_size),
                    "area_light.size",
                ),
                area_light_d65_scale=_finite_float(
                    area_light.get("scale", DEFAULT_SCENE_LAYOUT.area_light_d65_scale),
                    "area_light.scale",
                ),
            )
        elif area_light.get("type") == "rectangle_d65":
            layout = replace(
                layout,
                area_light_position=_vector3(
                    area_light.get("position"), "area_light.position"
                ),
                area_light_target=_vector3(
                    area_light.get("target"), "area_light.target"
                ),
                area_light_up=_vector3(area_light.get("up"), "area_light.up"),
                area_light_size=_vector2(area_light.get("size"), "area_light.size"),
                area_light_d65_scale=_finite_float(
                    area_light.get("scale"), "area_light.scale"
                ),
            )
        else:
            raise ValueError(
                "area_light.type must be 'rectangle_d65' or 'camera_rectangle_d65'"
            )
    validate_scene_layout(layout)
    return layout


def load_scene_layout(path: Path) -> SceneLayout:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid scene JSON in {path}: {error}") from error
    return scene_layout_from_dict(data)


def save_scene_layout(path: Path, layout: SceneLayout) -> None:
    validate_scene_layout(layout)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(layout.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
