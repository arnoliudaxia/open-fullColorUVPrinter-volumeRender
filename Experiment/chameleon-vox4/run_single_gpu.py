"""Replay the 20 standalone renders; see README.md for input and timing conventions."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = (("environment", "prbvolpath"), ("environment", "forward"),
         ("environment", "backward"), ("area", "forward"), ("area", "backward"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voxel-npz", type=Path, default=ROOT / "Data/变色龙vox4/voxel/voxels.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/chameleon-vox4")
    parser.add_argument("--gpu", type=int, default=0, help="Ordinal among visible GPUs")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without rendering")
    args = parser.parse_args()
    if not args.dry_run:
        if not args.voxel_npz.is_file():
            parser.error("Supply the original voxel file using --voxel-npz (not included in Git)")
        args.output_dir.mkdir(parents=True, exist_ok=False)  # Never overwrite a previous run.

    for spp in (32, 64, 96, 128):
        for light, mode in CASES:
            folder = args.output_dir.resolve() / f"{light}_{mode}" / f"spp_{spp:03d}"
            cmd = [
                sys.executable, "Render/render_voxel.py", "--integrator", mode,
                "--voxel-npz", str(args.voxel_npz.resolve()),
                "--material-map", str(HERE / "config/material_index.json"),
                "--material-dir", "config/Material",
                "--scene-config", str(HERE / "config" / f"{light}.json"),
                "--x-dpi", "600", "--y-dpi", "300", "--layer-thickness-um", "14",
                "--material-reference-layer-um", "14", "--width", "1024", "--height", "1024",
                "--spp", str(spp), "--seed", "61000", "--hide-emitters", "--max-depth", "12",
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
            row = dict(trial="initial", spp=spp, light=light, integrator=mode,
                       gpu=run["cuda_devices"][0],
                       band_seconds=sum(b["render_seconds"] for b in run["bands"]),
                       renderer_seconds=run["elapsed_seconds"], process_seconds=elapsed,
                       mean_CIE_Y=mean_y, started=started)
            with (args.output_dir / "single_gpu.csv").open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
