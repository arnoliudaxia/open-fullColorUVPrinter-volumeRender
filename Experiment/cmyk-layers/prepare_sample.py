"""Prepare an unbacked, homogeneous ink mixture and its DS-210 reference. No rendering."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from summarize import rgb8
from utility.color import spectral_reflectance_to_xyz, xyz_to_lab

DATA = ROOT / "config/光谱数据/色差仪光谱.csv"
MATERIALS = ROOT / "config/Material"
WL = np.arange(400, 701, 10)
SIDE_MM, XY, PITCH_UM = 50, 128, 14


def measurement(path, name):
    # The sheet grows over time. Match the full name, never its current row number.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        matches = [r for r in csv.DictReader(stream) if r["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected exactly one {name!r}, found {len(matches)}")
    row = matches[0]
    r = np.array([float(row[f"{w}nm"]) for w in WL]) / 100
    xyz = spectral_reflectance_to_xyz(WL, r)
    rgb = rgb8(xyz)
    return {"name": name, "wavelength_nm": WL.tolist(), "reflectance": r.tolist(),
            "instrument_lab": [float(row[k]) for k in "Lab"], "xyz_d65_2deg": xyz,
            "lab_d65_2deg": xyz_to_lab(xyz), "srgb8": rgb.tolist(), "hex": "#%02X%02X%02X" % tuple(rgb)}


def mix_coefficients(fractions):
    # Only absorption and scattering are additive, not albedo, RGB or reflectance.
    mixed = np.zeros((len(WL), 2))
    for name, fraction in fractions.items():
        data = np.genfromtxt(MATERIALS / f"{name}.csv", names=True, delimiter=",")
        np.testing.assert_array_equal(data["wavelength_nm"], WL)
        mixed += fraction * np.column_stack((data["sigma_a_per_layer"], data["sigma_s_per_layer"]))
    if not np.all(np.isfinite(mixed)) or np.any(mixed < 0):
        raise ValueError("Expected finite non-negative absorption and scattering")
    extinction = mixed.sum(axis=1)
    albedo = np.divide(mixed[:, 1], extinction, out=np.zeros_like(extinction), where=extinction > 0)
    return np.column_stack((WL, mixed, extinction, albedo))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", required=True, help="Exact name in the instrument CSV")
    parser.add_argument("--measurements", type=Path, default=DATA)
    parser.add_argument("--mix", nargs="+", required=True, metavar="INK=WEIGHT")
    parser.add_argument("--layers", required=True, type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    palette = json.loads((MATERIALS / "material_index.json").read_text())["material_to_index"]
    weights = {}
    for item in args.mix:
        ink, _, value = item.partition("=")
        if ink not in palette or ink in weights or not value:
            parser.error(f"Expected a unique material and weight: {item}")
        weights[ink] = float(value)
    total = sum(weights.values())
    if not np.isfinite(total) or min(weights.values()) <= 0 or args.layers <= 0:
        parser.error("Weights and layer count must be positive and finite")
    fractions = {k: v / total for k, v in weights.items()}
    reference = measurement(args.measurements, args.sample)
    coefficients = mix_coefficients(fractions)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reference.update(fractions=fractions, layers=args.layers, white_backing_layers=0,
                     extent_mm=[SIDE_MM, SIDE_MM, args.layers * PITCH_UM / 1000],
                     xy_dpi=XY * 25.4 / SIDE_MM, layer_thickness_um=PITCH_UM)
    (output / "sample.json").write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n")
    (output / "material_index.json").write_text(json.dumps({
        "bits_per_index": 4, "material_to_index": {"mixture": 0}}, indent=2) + "\n")
    np.savetxt(output / "mixture.csv", coefficients, delimiter=",", comments="",
               header="wavelength_nm,sigma_a_per_layer,sigma_s_per_layer,sigma_t_per_layer,albedo")
    # Both nibbles are index 0 (solid mixture); this palette has no air or backing.
    np.savez_compressed(output / "voxels.npz", bits_per_index=np.uint8(4),
                        shape_zyx=np.uint32([args.layers, XY, XY]),
                        material_indices_packed=np.zeros((args.layers, XY, XY // 2), dtype=np.uint8))
    print(f"{args.sample}: {reference['hex']} at D65/2°; inputs: {output}")


if __name__ == "__main__":
    main()
