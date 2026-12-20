"""Time independent, serial Stable62 CLI renders against the archived chameleon baseline."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NPZ_SHA256 = "4d7952840e9bc04213140f984b90f8dabb20dde1db0153cbd525fc2f905c8e4f"
X, Y, Z = 784, 590, 2725
X_MM, Y_MM, Z_MM = X * 25.4 / 600, Y * 25.4 / 300, Z * 0.014
# Match display pixel count, not ray count. The latter is fixed by the input grid.
CASES = [
    ("z_1mp", [2], math.sqrt(X_MM * Y_MM) / 1024, X * Y),
    ("y_1mp", [3], math.sqrt(X_MM * Z_MM) / 1024, X * Z),
    ("x_1mp", [6], math.sqrt(Y_MM * Z_MM) / 1024, Y * Z),
    ("y_default", [3], 0.125, X * Z),
    ("six_default", list(range(1, 7)), 0.125, X * Y + X * Z + Y * Z),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voxel-npz", type=Path, default=ROOT / "Data/变色龙vox4/voxel/voxels.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/chameleon-vox4-km")
    parser.add_argument("--gpu", type=int, default=1, help="Physical NVIDIA GPU index (default: 1)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not args.dry_run:
        with args.voxel_npz.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != NPZ_SHA256:
                parser.error("Expected the same 2725 x 590 x 784 voxel NPZ as single_gpu.csv")
        uuid = subprocess.check_output([
            "nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader",
        ], text=True).strip()
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
        output.mkdir(parents=True, exist_ok=False)

    for trial in range(1, 4):
        for case, views, pixel_mm, columns in CASES:
            folder = output / f"trial_{trial}" / case
            cmd = [sys.executable, "Render/vox4/render_voxel.py", "--device", "cuda",
                   "--voxel-npz", str(args.voxel_npz.resolve()), "--material-map", str(HERE / "config/material_index.json"),
                   "--x-dpi", "600", "--y-dpi", "300", "--layer-thickness-um", "14", "--reverse-z",
                   "--views", *map(str, views), "--pixel-mm", str(pixel_mm), "--ray-batch", "8192",
                   "--footprint", "box", "--output-dir", str(folder)]
            print(shlex.join(cmd), flush=True)
            if args.dry_run:
                continue
            folder.mkdir(parents=True)
            with (folder / "render.log").open("w") as log:
                started = datetime.now().astimezone().isoformat()
                t0 = perf_counter()
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                elapsed = perf_counter() - t0
            run = json.loads((folder / "result.json").read_text())
            if run["device"] != "cuda" or list(map(int, run["views"])) != views:
                raise RuntimeError(f"Unexpected device or views in {folder}")
            shapes = [v["backgrounds"]["black"]["camera"]["shape"] for v in run["views"].values()]
            row = dict(trial=trial, case=case, gpu=args.gpu, gpu_uuid=uuid, views=" ".join(map(str, views)),
                       pixel_mm=pixel_mm, size_wh=" ".join(f"{w}x{h}" for h, w, _ in shapes),
                       native_columns=columns, renderer_seconds=run["elapsed_seconds"],
                       process_seconds=elapsed, started=started)
            with (output / "vox4.csv").open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            print(f"{case} trial {trial}: {run['elapsed_seconds']:.3f}s / {elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    main()
