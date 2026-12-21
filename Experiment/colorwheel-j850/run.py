"""Replay the J850 color wheel renders from an existing voxel NPZ."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = HERE / "config"
IORS = (("ior100", "1.00"), ("ior150", "1.50"))


def spectral(light, spp, depth, shape=None, ior=None, *, size=1024, seed=61000):
    flags = ["--light", light, "--width", str(size), "--height", str(size),
             "--spp", str(spp), "--max-depth", str(depth), "--seed", str(seed)]
    if shape:
        flags += ["--boundary-shape", shape, "--boundary-ior", ior]
    else:
        flags.append("--no-boundary")
    return flags


def boundary_views(parent, shape, ior, depth):
    for view, light, spp in (("topdown", "environment", 128), ("matched", "environment", 128),
                             ("topdown", "area", 256), ("matched", "area", 512)):
        yield f"{parent}/{view}_{light}", view, spectral(light, spp, depth, shape, ior)


def plan(suite):
    """Yield relative output directory, scene (None for Vox4), and render settings."""
    if suite in ("all", "null"):
        for view, prefix in (("topdown", "topdown_"), ("oblique", ""), ("matched", "photo_check/matched_")):
            for light in ("environment", "area"):
                yield prefix + light, view, spectral(light, 64, 12)

    if suite in ("all", "vox4"):
        yield "vox4", None, ["--device", "cuda", "--reverse-z", "--views", "1", "2", "3", "4", "5", "6",
                             "--pixel-mm", "0.125", "--ray-batch", "8192", "--footprint", "box"]

    if suite in ("all", "cylinder"):
        for depth, parent in ((12, "dielectric_test"), (96, "dielectric_test/depth96")):
            for name, ior in IORS:
                yield from boundary_views(f"{parent}/{name}", "cylinder", ior, depth)

    if suite in ("all", "depth"):
        for name, ior in IORS:
            for depth in (12, 48, 96, 192, 384):
                folder = f"dielectric_test/depth/{name}_d{depth}"
                yield folder, "topdown", spectral("environment", 192, depth, "cylinder", ior, size=320)

    if suite in ("all", "voxel"):
        yield from boundary_views("voxel_face_test", "voxel", "1.50", 96)
        yield "voxel_face_test/repeat_environment", "matched", spectral(
            "environment", 128, 96, "voxel", "1.50", seed=81523)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "null", "vox4", "cylinder", "depth", "voxel"), default="all")
    parser.add_argument("--gpu", type=int, default=0, help="Ordinal among visible CUDA devices")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without checking inputs or writing files")
    parser.add_argument("--voxel-npz", type=Path, default=ROOT / "outputs/colorwheel_flat_tri_j850/voxels.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/colorwheel-j850-replay")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be non-negative")

    jobs = list(plan(args.suite))
    output = args.output_dir.absolute()
    material = CONFIG / "material_index.json"
    scenes = {view: CONFIG / f"{view}.json" for _, view, _ in jobs if view}
    # Vox4 has no --gpus option. Select the same visible ordinal as the spectral CLI.
    device = str(args.gpu)
    if args.suite in ("all", "vox4") and "CUDA_VISIBLE_DEVICES" in os.environ:
        visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if args.gpu >= len(visible):
            parser.error("--gpu exceeds CUDA_VISIBLE_DEVICES")
        device = visible[args.gpu].strip()

    if not args.dry_run:
        for path in (args.voxel_npz, material, *scenes.values()):
            if not path.is_file():
                parser.error(f"Missing input: {path}")
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"Refusing to overwrite: {output}")

    common = ["--voxel-npz", str(args.voxel_npz.resolve()), "--material-map", str(material),
              "--x-dpi", "600", "--y-dpi", "300", "--layer-thickness-um", "14"]
    for folder, view, flags in jobs:
        if view is None:
            cmd = [sys.executable, "Render/vox4/render_voxel.py", *common]
            env = {"CUDA_VISIBLE_DEVICES": device}
        else:
            cmd = [sys.executable, "Render/render_voxel.py", *common, "--gpus", str(args.gpu),
                   "--material-dir", "config/Material", "--material-reference-layer-um", "14",
                   "--scene-config", str(scenes[view])]
            env = {}
        cmd += [*flags, "--output-dir", str(output / folder)]
        print(*(f"{key}={value}" for key, value in env.items()), shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env}, check=True)


if __name__ == "__main__":
    main()
