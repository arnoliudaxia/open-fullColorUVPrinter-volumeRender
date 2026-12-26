"""Compare two_layer_uru, spectral voxel transport and Vox4 on solid CMYK/W slabs."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MATERIALS = ROOT / "config/Material"
MAP = MATERIALS / "material_index.json"
INKS = {"C": "blue", "M": "red", "Y": "yellow", "K": "black"}
LAYERS = range(10, 51, 10)
SIDE_MM, PIXELS, PITCH_UM = 50, 128, 14
N, G = 1.45, 0.4


def make_slab(path, material, layers, white_layers):
    indices = json.loads(MAP.read_text())["material_to_index"]
    # Each slice is uniform: both nibbles contain the same material. +Z is up.
    nz = white_layers + layers
    packed = np.empty((nz, PIXELS, PIXELS // 2), dtype=np.uint8)
    packed[:white_layers] = 0x11 * indices["white"]
    packed[white_layers:] = 0x11 * indices[material]
    np.savez_compressed(path, material_indices_packed=packed, bits_per_index=np.uint8(4),
                        shape_zyx=np.array([nz, PIXELS, PIXELS], dtype=np.uint32))


def angular_views(folder, nz):
    """Integrate 2*mu*R(mu) dmu. For a laterally uniform slab azimuth is redundant."""
    scene = json.loads((HERE / "top.json").read_text())
    top = nz * PITCH_UM / 1000 / (2 * SIDE_MM)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    views = []
    for i, (mu, weight) in enumerate(zip((nodes + 1) / 2, weights, strict=True)):
        # Aim at the top, not the box centre. Even the most grazing view's
        # 1-degree field must stay on that face, not the side of the white base.
        scene["camera"].update(position=[0.3 * math.sqrt(1 - mu**2), 0, top + 0.3 * mu],
                               target=[0, 0, top], fov_degrees=1)
        name = f"angle_{i:02d}"
        (folder / f"{name}.json").write_text(json.dumps(scene, indent=2) + "\n")
        views.append({"view": name, "mu": float(mu), "weight": float(weight * mu)})
    (folder / "quadrature.json").write_text(json.dumps(views, indent=2) + "\n")
    return [folder / f"{v['view']}.json" for v in views]


def run_case(folder, material, layers, args):
    folder.mkdir()
    slab = folder / "voxels.npz"
    make_slab(slab, material, layers, args.white_layers)
    angles = angular_views(folder, layers + args.white_layers)

    def run(*command):
        command = list(map(str, command))
        with (folder / "run.log").open("a") as log:
            print(shlex.join(command), file=log, flush=True)
            subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})

    root = args.simulate_root
    run(root / ".venv/bin/python", root / "CMYW2RGB/two_layer_uru.py", "--mix", f"{material}=1",
        "--layers", layers, "--white-layers", args.white_layers, "--material-dir", MATERIALS,
        "--n", N, "--g", G, "--quad-pts", 32, "--output", folder / "ad", "--no-plot")
    common = ["--voxel-npz", slab, "--material-map", MAP, "--xy-dpi", PIXELS * 25.4 / SIDE_MM,
              "--layer-thickness-um", PITCH_UM]
    run(sys.executable, "Render/vox4/render_voxel.py", *common, "--views", 1,
        "--pixel-mm", SIDE_MM / PIXELS, "--output-dir", folder / "vox4")
    for name, size, scenes in [("render", PIXELS, [HERE / "top.json"]), ("hemi", 32, angles)]:
        run(sys.executable, "Render/render_voxel.py", *common, "--material-dir", MATERIALS,
            "--boundary-shape", "box", "--boundary-ior", N, "--no-auto-meter",
            "--max-depth", 4096, "--width", size, "--height", size, "--spp", args.spp,
            *(arg for scene in scenes for arg in ("--scene-config", scene)),
            "--output-dir", folder / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/cmyk-layers")
    parser.add_argument("--simulate-root", type=Path, default=Path.home() / "Projects/simulateLayersLight")
    parser.add_argument("--inks", choices=list(INKS), nargs="+", default=list(INKS),
                        help="Render a subset, e.g. --inks Y (the full chart requires all four inks)")
    parser.add_argument("--white-layers", type=int, default=1080)
    parser.add_argument("--spp", type=int, default=256)
    parser.add_argument("--summarize-only", action="store_true", help="Rebuild tables and charts from existing results")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    cases = [(output / f"{ink}{layers}", ink, layers) for ink in INKS if ink in args.inks for layers in LAYERS]
    if not args.summarize_only:
        if not 0 < args.white_layers <= SIDE_MM * 1000 // PITCH_UM - max(LAYERS) or args.spp <= 0:
            parser.error("Require positive spp and white layers, with total slab height <= 50 mm")
        args.simulate_root = args.simulate_root.expanduser().resolve()
        for name in (".venv/bin/python", "CMYW2RGB/two_layer_uru.py"):
            if not (args.simulate_root / name).is_file():
                parser.error(f"Missing {args.simulate_root / name}")
        if output.exists():
            parser.error(f"Refusing to overwrite {output}; choose another --output-dir or use --summarize-only")
        output.mkdir(parents=True)
        for i, (folder, ink, layers) in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] {folder.name}: {folder / 'run.log'}", flush=True)
            run_case(folder, INKS[ink], layers, args)

    sys.path.insert(0, str(ROOT))
    from summarize import summarize
    white_layers = summarize(output, cases)
    if set(args.inks) == set(INKS):
        from plot import plot
        plot(output, white_layers)
        print(f"Charts: {output / 'comparison.png'}, {output / 'normal.png'}")
    print(f"Results: {output / 'colors.csv'}, {output / 'spectra.csv'}")


if __name__ == "__main__":
    main()
