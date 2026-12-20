"""Render 4-bit print voxels with VoxSlice 4.0's Stable62 orthographic model."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Render.vox4.optics import AIR, DISPLAY_EXPOSURE, PACK_PATH, Stable62  # noqa: E402
from Render.vox4.volume import load_volume  # noqa: E402
from utility.contact_sheet import save_contact_sheet  # noqa: E402


# Production print preview in VoxSlice_4_0 f37e108, mesh_optix/pipeline.py.
ROTATIONS = (0, 2, 0, 0, 3, 3)
BACKGROUNDS = {"black": 0.0, "white": 1.0}


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive value")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voxel-npz", type=Path, default=(
        ROOT / "examples/Part0OnWhiteNoBlack/part0OnWhiteNoBlack.npz"))
    parser.add_argument("--material-map", type=Path, default=ROOT / "config/Material/material_index.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/vox4")
    parser.add_argument("--xy-dpi", type=positive, default=300, help="Fallback DPI for both axes")
    parser.add_argument("--x-dpi", type=positive)
    parser.add_argument("--y-dpi", type=positive)
    parser.add_argument("--layer-thickness-um", type=positive, default=14)
    parser.add_argument("--reverse-z", action="store_true",
                        help="Restore original PNG order if the NPZ was packed in reverse")
    parser.add_argument("--views", type=int, nargs="+", choices=range(1, 7), default=list(range(1, 7)),
                        help="VoxSlice print view numbers (default: all six)")
    parser.add_argument("--pixel-mm", type=positive, default=0.125, help="Output pixel pitch in mm")
    parser.add_argument("--footprint", choices=("box", "material"), default="box",
                        help="Apply interfaces to the whole box or only to non-air columns")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--ray-batch", type=int, default=8192, help="Columns per transport batch")
    args = parser.parse_args(argv)
    if args.ray_batch < 1:
        parser.error("--ray-batch must be positive")
    args.x_dpi = args.x_dpi or args.xy_dpi
    args.y_dpi = args.y_dpi or args.xy_dpi
    args.views = list(dict.fromkeys(args.views))
    return args


def render_axis(volume, pitch_zyx, axis, views, engine, args):
    """Trace each column once for both observing directions and both backings."""
    # Depth/row/column order: ZYX, YXZ, XZY. Transpose without copying the volume.
    axes = (axis, (axis + 1) % 3, (axis + 2) % 3)
    stack = volume.transpose(axes)
    _, height, width = stack.shape
    count = height * width
    layer = engine.layer(pitch_zyx[axis])
    extents = [height * pitch_zyx[axes[1]], width * pitch_zyx[axes[2]]]
    native = {(view, bg): np.empty((count, 3)) for view in views for bg in BACKGROUNDS}
    unit = engine.band_to_camera.sum(axis=0)
    for start in range(0, count, args.ray_batch):
        end = min(start + args.ray_batch, count)
        pixels = np.arange(start, end)
        rays = np.ascontiguousarray(stack[:, pixels // width, pixels % width])
        front, back, trans = engine.transport(rays, layer)
        outside = np.all(rays == AIR, axis=0) if args.footprint == "material" else None
        for view in views:
            # The odd member of each pair observes from the high-index end.
            near, far = (back, front) if view % 2 else (front, back)
            for bg, backing in BACKGROUNDS.items():
                rgb = engine.finish(near, far, trans, backing)
                if outside is not None:
                    rgb[outside] = backing * unit
                native[view, bg][start:end] = rgb

    size = tuple(max(1, math.ceil(mm / args.pixel_mm)) for mm in reversed(extents))
    weight = cv2.resize(np.ones((height, width)), size, interpolation=cv2.INTER_AREA)
    for (view, bg), pixels in native.items():
        image = pixels.reshape(height, width, 3)
        if view % 2 == 0:
            image = image[::-1]
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA) / weight[..., None]
        yield view, bg, extents, np.rot90(small, ROTATIONS[view - 1])


def save_image(output, stem, rgb, engine):
    # The .f32 is in camera channels, not display-linear sRGB. Quantize to
    # float32 before display conversion, matching the upstream file contract.
    linear = np.ascontiguousarray(rgb, dtype="<f4")
    linear.tofile(output / f"{stem}.f32")
    Image.fromarray(engine.encode(linear)).save(output / f"{stem}.png")
    return {"image": f"{stem}.png", "linear": f"{stem}.f32", "shape": list(linear.shape)}


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    output = args.output_dir
    engine = Stable62(args.device)
    pitch = (args.layer_thickness_um / 1000, 25.4 / args.y_dpi, 25.4 / args.x_dpi)
    volume = load_volume(args.voxel_npz, args.material_map)
    if args.reverse_z:
        volume = volume[::-1]
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "model": "Stable62", "model_version": engine.pack["release_version"],
        "parameter_sha256": hashlib.sha256(PACK_PATH.read_bytes()).hexdigest(),
        "voxel_npz": str(args.voxel_npz), "material_map": str(args.material_map),
        "shape_zyx": list(volume.shape), "pitch_row_col_slice_mm": [pitch[1], pitch[2], pitch[0]],
        "reverse_z": args.reverse_z, "pixel_mm": args.pixel_mm,
        "device": engine.device, "ray_batch": args.ray_batch, "footprint": args.footprint,
        "display_exposure": DISPLAY_EXPOSURE, "views": {},
    }
    print(f"Stable62: {engine.device}, ZYX={volume.shape}, views={args.views}", flush=True)
    for axis in range(3):
        views = [v for v in args.views if (v - 1) // 2 == axis]
        if not views:
            continue
        print(f"Trace {'ZYX'[axis]}: {views}", flush=True)
        for view, bg, extents, optical in render_axis(volume, pitch, axis, views, engine, args):
            entry = record["views"].setdefault(view, {
                "rotation_quarter_turns": ROTATIONS[view - 1], "extent_mm": extents, "backgrounds": {},
            })
            entry["backgrounds"][bg] = {
                kind: save_image(output, f"v{view}_{bg}_{kind}", image, engine)
                for kind, image in (("optical", optical), ("camera", engine.camera(optical)))
            }
    save_contact_sheet(output / "contact_sheet.png", [
        (f"View {v} / {bg}", output / f"v{v}_{bg}_camera.png")
        for v in args.views for bg in BACKGROUNDS
    ])
    record["elapsed_seconds"] = time.perf_counter() - started
    (output / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {record['elapsed_seconds']:.2f}s: {output / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
