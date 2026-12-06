#!/usr/bin/env python3
"""Convert a folder of material-color PNG slices to a Render voxel NPZ."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MATERIAL_MAP = PROJECT_ROOT / "config/Material/material_index.json"

# Exact project colors seen in the source GCVF files and canonical J55 PNGs.
# A material can have multiple accepted source colors, but every output voxel
# stores only that material's 4-bit index.
KNOWN_MATERIAL_RGBA = {
    "white": [(255, 255, 255, 255)],
    "yellow": [(255, 255, 0, 255), (255, 224, 53, 255)],
    "blue": [(0, 255, 255, 255), (17, 175, 219, 255)],
    "red": [(255, 0, 255, 255), (219, 17, 114, 255)],
    "black": [(0, 0, 0, 255)],
    "clear": [(0, 0, 0, 0)],
}


@dataclass(frozen=True)
class ColorAssignment:
    material: str
    index: int
    reference_rgba: tuple[int, int, int, int]
    method: str
    distance: float


def natural_key(path: Path) -> tuple[tuple[int, object], ...]:
    """Sort slice.2.png before slice.10.png."""
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", path.name)
    )


def parse_rgba(text: str) -> tuple[int, int, int, int]:
    value = text.strip()
    if value.startswith("#"):
        hexadecimal = value[1:]
        if len(hexadecimal) == 6:
            hexadecimal += "ff"
        if len(hexadecimal) != 8:
            raise argparse.ArgumentTypeError("hex RGBA must be #RRGGBB or #RRGGBBAA")
        try:
            rgba = tuple(
                int(hexadecimal[offset : offset + 2], 16)
                for offset in range(0, 8, 2)
            )
        except ValueError as error:
            raise argparse.ArgumentTypeError("RGBA contains non-hex characters") from error
    else:
        try:
            rgba = tuple(int(channel.strip()) for channel in value.split(","))
        except ValueError as error:
            raise argparse.ArgumentTypeError("RGBA channels must be integers") from error
    if len(rgba) != 4 or any(channel < 0 or channel > 255 for channel in rgba):
        raise argparse.ArgumentTypeError("RGBA must contain four values in 0..255")
    return rgba  # type: ignore[return-value]


def parse_rgba_mapping(text: str) -> tuple[tuple[int, int, int, int], str]:
    try:
        rgba_text, material = text.rsplit("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("mapping must be RGBA=MATERIAL") from error
    material = material.strip()
    if not material:
        raise argparse.ArgumentTypeError("mapping material name cannot be empty")
    return parse_rgba(rgba_text), material


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png_dir", type=Path, help="folder containing XY PNG slices")
    parser.add_argument(
        "output_npz",
        type=Path,
        nargs="?",
        help="output NPZ; defaults to PNG_DIR/voxel_material_indices.npz",
    )
    parser.add_argument(
        "--material-map",
        type=Path,
        default=DEFAULT_MATERIAL_MAP,
        help="JSON containing material_to_index",
    )
    parser.add_argument("--input-glob", default="*.png")
    parser.add_argument(
        "--map-rgba",
        action="append",
        type=parse_rgba_mapping,
        default=[],
        metavar="RGBA=MATERIAL",
        help="add/override an exact color mapping, e.g. '#ffffff=white'",
    )
    parser.add_argument(
        "--strict-colors",
        action="store_true",
        help="reject colors without an exact mapping instead of nearest matching",
    )
    parser.add_argument(
        "--alpha-weight",
        type=float,
        default=4.0,
        help="alpha-channel weight in nearest RGBA distance (default: 4)",
    )
    parser.add_argument(
        "--mapping-report",
        type=Path,
        help="mapping JSON path; defaults beside output NPZ",
    )
    parser.add_argument(
        "--mapping-visualization",
        type=Path,
        help="mapping PNG path; defaults beside output NPZ",
    )
    parser.add_argument(
        "--keep-z-order",
        action="store_true",
        help="do not reverse naturally sorted PNGs (default reverses Z)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite output NPZ, mapping JSON, and visualization PNG",
    )
    return parser.parse_args()


def load_material_map(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("material_to_index")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path} does not contain a non-empty material_to_index")
    material_to_index = {str(name): int(index) for name, index in raw.items()}
    indices = list(material_to_index.values())
    if len(set(indices)) != len(indices):
        raise ValueError("material indices must be unique")
    if any(index < 0 or index > 15 for index in indices):
        raise ValueError("4-bit material indices must be in 0..15")
    return material_to_index


def build_color_data(
    material_to_index: dict[str, int],
    explicit: list[tuple[tuple[int, int, int, int], str]],
) -> tuple[
    dict[tuple[int, int, int, int], ColorAssignment],
    list[tuple[tuple[int, int, int, int], str, int]],
]:
    exact: dict[tuple[int, int, int, int], ColorAssignment] = {}
    references: list[tuple[tuple[int, int, int, int], str, int]] = []
    for material, index in material_to_index.items():
        for rgba in KNOWN_MATERIAL_RGBA.get(material, []):
            assignment = ColorAssignment(material, index, rgba, "exact", 0.0)
            previous = exact.get(rgba)
            if previous is not None and previous != assignment:
                raise ValueError(f"built-in RGBA {rgba} maps to multiple materials")
            exact[rgba] = assignment
            references.append((rgba, material, index))
    for rgba, material in explicit:
        if material not in material_to_index:
            raise ValueError(
                f"--map-rgba refers to {material!r}, which is absent from material map"
            )
        index = material_to_index[material]
        exact[rgba] = ColorAssignment(material, index, rgba, "explicit", 0.0)
        references.append((rgba, material, index))
    missing_references = sorted(
        material
        for material in material_to_index
        if not any(reference[1] == material for reference in references)
    )
    if missing_references:
        raise ValueError(
            "materials have no reference RGBA; add --map-rgba for: "
            f"{missing_references}"
        )
    return exact, references


def nearest_assignment(
    rgba: tuple[int, int, int, int],
    references: list[tuple[tuple[int, int, int, int], str, int]],
    alpha_weight: float,
) -> ColorAssignment:
    source = np.asarray(rgba, dtype=np.float64)
    best: tuple[float, int, str, tuple[int, int, int, int]] | None = None
    for reference_rgba, material, index in references:
        difference = source - np.asarray(reference_rgba, dtype=np.float64)
        difference[3] *= alpha_weight
        candidate = (
            float(np.linalg.norm(difference)),
            index,
            material,
            reference_rgba,
        )
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("no material reference colors are available")
    distance, index, material, reference_rgba = best
    return ColorAssignment(material, index, reference_rgba, "nearest", distance)


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def draw_mapping_visualization(
    path: Path,
    assignments: dict[tuple[int, int, int, int], ColorAssignment],
    source_counts: Counter[tuple[int, int, int, int]],
    material_counts: Counter[str],
) -> None:
    ordered = sorted(source_counts, key=lambda rgba: (-source_counts[rgba], rgba))
    row_height = 70
    header_height = 126
    width = 1320
    height = header_height + row_height * len(ordered) + 28
    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(25)
    body_font = load_font(17)
    small_font = load_font(14)

    draw.text((28, 20), "PNG RGBA -> Render material mapping", fill=(24, 30, 42), font=title_font)
    totals = ", ".join(
        f"{material}={count:,}" for material, count in sorted(material_counts.items())
    )
    draw.text((28, 62), totals, fill=(55, 65, 81), font=body_font)
    draw.text(
        (28, 94),
        "Source RGBA                         target reference / material                         method, distance, voxels",
        fill=(90, 98, 112),
        font=small_font,
    )

    for row, rgba in enumerate(ordered):
        assignment = assignments[rgba]
        y = header_height + row * row_height
        if row % 2:
            draw.rectangle((16, y, width - 16, y + row_height), fill=(238, 241, 245))
        draw.rounded_rectangle((30, y + 13, 74, y + 57), radius=5, fill=rgba[:3], outline=(80, 80, 80))
        draw.text((88, y + 23), str(rgba), fill=(25, 30, 38), font=body_font)
        draw.text((372, y + 22), "->", fill=(80, 88, 100), font=title_font)
        target = assignment.reference_rgba
        draw.rounded_rectangle((430, y + 13, 474, y + 57), radius=5, fill=target[:3], outline=(80, 80, 80))
        draw.text(
            (488, y + 14),
            f"{target}  {assignment.material}[{assignment.index}]",
            fill=(25, 30, 38),
            font=body_font,
        )
        method_color = (25, 125, 75) if assignment.method != "nearest" else (185, 92, 20)
        draw.text(
            (900, y + 14),
            f"{assignment.method}; d={assignment.distance:.2f}",
            fill=method_color,
            font=body_font,
        )
        draw.text(
            (900, y + 39),
            f"{source_counts[rgba]:,} voxels",
            fill=(55, 65, 81),
            font=small_font,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    canvas.save(temporary, format="PNG")
    temporary.replace(path)


def write_mapping_report(
    path: Path,
    args: argparse.Namespace,
    output: Path,
    shape: tuple[int, int, int],
    paths: list[Path],
    assignments: dict[tuple[int, int, int, int], ColorAssignment],
    source_counts: Counter[tuple[int, int, int, int]],
    material_counts: Counter[str],
) -> None:
    rows = []
    for rgba in sorted(source_counts, key=lambda color: (-source_counts[color], color)):
        assignment = assignments[rgba]
        rows.append(
            {
                "source_rgba": list(rgba),
                "voxel_count": source_counts[rgba],
                "material": assignment.material,
                "index": assignment.index,
                "reference_rgba": list(assignment.reference_rgba),
                "method": assignment.method,
                "rgba_distance": assignment.distance,
            }
        )
    report = {
        "input_directory": str(args.png_dir),
        "output_npz": str(output),
        "shape_zyx": list(shape),
        "z_order": "natural" if args.keep_z_order else "reversed_natural",
        "z0_source": paths[0].name,
        "z_last_source": paths[-1].name,
        "nearest_matching": not args.strict_colors,
        "alpha_weight": args.alpha_weight,
        "material_voxel_counts": dict(material_counts),
        "assignments": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def discover_pngs(folder: Path, pattern: str, reverse_z: bool) -> list[Path]:
    if not folder.is_dir():
        raise ValueError(f"PNG directory does not exist: {folder}")
    paths = sorted(
        (path for path in folder.glob(pattern) if path.is_file()), key=natural_key
    )
    if not paths:
        raise ValueError(f"no PNG files matched {pattern!r} in {folder}")
    if reverse_z:
        paths.reverse()
    return paths


def convert(args: argparse.Namespace) -> None:
    output = args.output_npz or args.png_dir / "voxel_material_indices.npz"
    report_path = args.mapping_report or output.with_suffix(".material_mapping.json")
    visualization_path = args.mapping_visualization or output.with_suffix(
        ".material_mapping.png"
    )
    if args.alpha_weight < 0:
        raise ValueError("--alpha-weight must be non-negative")
    existing_outputs = [
        path for path in (output, report_path, visualization_path) if path.exists()
    ]
    if existing_outputs and not args.force:
        raise ValueError(
            "output exists; use --force to overwrite: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    material_to_index = load_material_map(args.material_map)
    exact_assignments, references = build_color_data(
        material_to_index, args.map_rgba
    )
    resolved_assignments = dict(exact_assignments)
    paths = discover_pngs(args.png_dir, args.input_glob, not args.keep_z_order)

    with Image.open(paths[0]) as first_image:
        width, height = first_image.size
    nz, ny, nx = len(paths), height, width
    packed = np.zeros((nz, ny, (nx + 1) // 2), dtype=np.uint8)
    material_counts: Counter[str] = Counter()
    source_counts: Counter[tuple[int, int, int, int]] = Counter()

    for z, path in enumerate(paths):
        with Image.open(path) as image:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        if rgba.shape != (ny, nx, 4):
            raise ValueError(
                f"{path} has shape {rgba.shape}, expected {(ny, nx, 4)}"
            )

        pixels = rgba.reshape(-1, 4).astype(np.uint32)
        rgba_keys = (
            (pixels[:, 0] << 24)
            | (pixels[:, 1] << 16)
            | (pixels[:, 2] << 8)
            | pixels[:, 3]
        )
        color_keys, inverse, counts = np.unique(
            rgba_keys, return_inverse=True, return_counts=True
        )
        slice_indices = np.empty(len(color_keys), dtype=np.uint8)
        for position, (color_key, count_value) in enumerate(zip(color_keys, counts)):
            key = int(color_key)
            color = (
                (key >> 24) & 0xFF,
                (key >> 16) & 0xFF,
                (key >> 8) & 0xFF,
                key & 0xFF,
            )
            assignment = resolved_assignments.get(color)
            if assignment is None:
                if args.strict_colors:
                    raise ValueError(
                        f"{path} contains RGBA {color} without an exact mapping; "
                        "remove --strict-colors or add --map-rgba RGBA=MATERIAL"
                    )
                assignment = nearest_assignment(color, references, args.alpha_weight)
                resolved_assignments[color] = assignment
            count = int(count_value)
            source_counts[color] += count
            material_counts[assignment.material] += count
            slice_indices[position] = assignment.index
        indices = slice_indices[inverse].reshape(ny, nx)

        packed[z] |= indices[:, 0::2]
        packed[z, :, : nx // 2] |= indices[:, 1::2] << 4
        if (z + 1) % 50 == 0 or z + 1 == nz:
            print(f"Converted slice {z + 1}/{nz}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            material_indices_packed=packed,
            shape_zyx=np.asarray((nz, ny, nx), dtype=np.uint32),
            bits_per_index=np.asarray(4, dtype=np.uint8),
        )
    temporary.replace(output)

    used_assignments = {
        color: resolved_assignments[color] for color in source_counts
    }
    write_mapping_report(
        report_path,
        args,
        output,
        (nz, ny, nx),
        paths,
        used_assignments,
        source_counts,
        material_counts,
    )
    draw_mapping_visualization(
        visualization_path, used_assignments, source_counts, material_counts
    )

    source_order = "natural order" if args.keep_z_order else "reversed natural order"
    print(f"Shape (Z, Y, X): {(nz, ny, nx)}")
    print(f"Packed shape: {packed.shape}, dtype={packed.dtype}")
    print(f"Z order: {source_order}")
    print(f"z=0 source: {paths[0].name}")
    print(f"z={nz - 1} source: {paths[-1].name}")
    print(f"Material counts: {dict(material_counts)}")
    print(f"NPZ: {output}")
    print(f"Mapping report: {report_path}")
    print(f"Mapping visualization: {visualization_path}")


def main() -> None:
    args = parse_args()
    try:
        convert(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
