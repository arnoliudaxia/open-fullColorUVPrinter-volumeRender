"""Run independent perspective views matching Vox4, or replay the old oblique view."""
import argparse
import csv
from datetime import datetime
from itertools import product
import json
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIGHTS = ("environment", "area")
# Final display dimensions of the ~1 MP Vox4 pairs after their in-plane rotations.
VIEW_SIZES = ((835, 1257), (1098, 956), (895, 1172))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voxel-npz", type=Path, default=ROOT / "Data/变色龙vox4/voxel/voxels.npz")
    parser.add_argument("--output-dir", type=Path)
    views = parser.add_mutually_exclusive_group()
    views.add_argument("--views", type=int, nargs="+", choices=range(1, 7),
                       help="Vox4 view numbers (default: all six, 16 and 32 spp)")
    views.add_argument("--legacy-view", action="store_true", help="Replay the original 1024² oblique view")
    parser.add_argument("--gpu", type=int, default=0, help="Ordinal among visible GPUs")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without rendering")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = ROOT / "outputs" / ("chameleon-vox4" if args.legacy_view else "chameleon-perspective")
    if not args.dry_run:
        if not args.voxel_npz.is_file():
            parser.error("Supply the original voxel file using --voxel-npz (not included in Git)")
        args.output_dir.mkdir(parents=True, exist_ok=False)  # Never overwrite a previous run.

    levels = (32, 64, 96, 128) if args.legacy_view else (16, 32)
    selected = [None] if args.legacy_view else list(dict.fromkeys(args.views or range(1, 7)))
    for view in selected:
        width, height = (1024, 1024) if view is None else VIEW_SIZES[(view - 1) // 2]
        base = args.output_dir.resolve() if view is None else args.output_dir.resolve() / f"v{view}"
        for spp, light in product(levels, LIGHTS):
            scene = HERE / "config" / (f"{light}.json" if view is None else f"v{view}.json")
            folder = base / light / f"spp_{spp:03d}"
            cmd = [
                sys.executable, "Render/render_voxel.py", "--light", light,
                "--voxel-npz", str(args.voxel_npz.resolve()),
                "--material-map", str(HERE / "config/material_index.json"),
                "--material-dir", "config/Material",
                "--scene-config", str(scene), "--no-boundary", "--no-auto-meter",
                "--x-dpi", "600", "--y-dpi", "300", "--layer-thickness-um", "14",
                "--material-reference-layer-um", "14", "--width", str(width), "--height", str(height),
                "--spp", str(spp), "--seed", "61000", "--max-depth", "12",
                "--gpus", str(args.gpu), "--output-dir", str(folder),
            ]
            print(shlex.join(cmd), flush=True)
            if args.dry_run:
                continue
            folder.mkdir(parents=True)
            with (folder / "render.log").open("w") as log:
                started = datetime.now().astimezone().isoformat()
                t0 = perf_counter()
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                elapsed = perf_counter() - t0
            run = json.loads((folder / "run_metadata.json").read_text())
            with np.load(folder / "spectral_rgb.npz") as data:
                mean_y = data["xyz"][..., 1].mean(dtype=np.float64)
            row = dict(trial="initial", spp=spp, light=run["light"], integrator=run["integrator"],
                       gpu=run["cuda_devices"][0],
                       band_seconds=sum(b["render_seconds"] for b in run["bands"]),
                       renderer_seconds=run["elapsed_seconds"], process_seconds=elapsed,
                       mean_CIE_Y=mean_y, started=started)
            if view is not None:
                row.update(view=view, width=width, height=height)
            print(f"{folder}: {run['elapsed_seconds']:.2f}s", flush=True)
            with (args.output_dir / "single_gpu.csv").open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
