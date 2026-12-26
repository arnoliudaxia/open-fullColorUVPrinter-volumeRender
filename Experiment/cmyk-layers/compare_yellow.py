"""Compare the five DS-210 yellow-on-white samples with a completed slab run."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from run import LAYERS
from summarize import display_lab, lab10, rgb8
from utility.color import delta_e_2000, spectral_reflectance_to_xyz, xyz_to_lab

MEASUREMENTS = Path.home() / "Projects/simulateLayersLight/shoot/色差仪光谱.csv"
WAVELENGTHS = np.arange(400, 701, 10)
MODEL_COLUMNS = {"uru": "uru", "render": "render_normal", "hemi": "render_hemi"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(measurements, results):
    raw = read_csv(measurements)
    colors = [r for r in read_csv(results / "colors.csv") if r["ink"] == "Y"]
    bands = [r for r in read_csv(results / "spectra.csv") if r["ink"] == "Y"]
    white_layers, = {int(r["white_layers"]) for r in colors}
    rows, spectra = [], []
    for n in LAYERS:
        name = f"{n}层黄在白上"
        matches = [r for r in raw if r["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"{measurements}: expected one {name}, found {len(matches)}")
        sample = matches[0]
        # The raw export uses percent; the zero-padded bands outside 400–700 nm
        # are not measurements. Do not use the separately exported Lab as D65/2°.
        measured = np.array([float(sample[f"{wl}nm"]) for wl in WAVELENGTHS]) / 100
        if not np.all((measured > 0) & (measured <= 1)):
            raise ValueError(f"{name}: missing or invalid raw reflectance")
        prediction, = [r for r in colors if int(r["layers"]) == n]
        group = sorted((r for r in bands if int(r["layers"]) == n), key=lambda r: int(r["wavelength_nm"]))
        np.testing.assert_array_equal([int(r["wavelength_nm"]) for r in group], WAVELENGTHS)
        curves = {"measured": measured}
        for method, column in MODEL_COLUMNS.items():
            curves[method] = np.array([float(r[column]) for r in group])
        for i, wl in enumerate(WAVELENGTHS):
            spectra.append({"layers": n, "white_layers": white_layers, "wavelength_nm": int(wl),
                            **{key: round(float(r[i]), 12) for key, r in curves.items()}})

        xyz = {key: spectral_reflectance_to_xyz(WAVELENGTHS, r) for key, r in curves.items()}
        lab = {key: xyz_to_lab(v) for key, v in xyz.items()}
        reference = rgb8(xyz["measured"])
        row = {"sample": name, "layers": n, "white_layers": white_layers,
               "measured_hex": "#%02X%02X%02X" % tuple(reference)}
        reference_lab = display_lab(reference)
        for method in (*MODEL_COLUMNS, "vox4"):
            color = prediction[f"{method}_hex"]
            row[f"{method}_hex"] = color
            display = display_lab(list(bytes.fromhex(color[1:])))
            row[f"de00_{method}"] = round(delta_e_2000(reference_lab, display), 5)
        # Vox4 provides camera channels, not a comparable 31-band reflectance.
        for method in MODEL_COLUMNS:
            row[f"spectral_de00_{method}"] = round(delta_e_2000(lab["measured"], lab[method]), 5)
            row[f"rmse_{method}"] = round(float(np.sqrt(np.mean((curves[method] - measured)**2))), 7)
        reported = [float(sample[k]) for k in "Lab"]
        for component, value in zip("Lab", reported, strict=True):
            row[f"instrument_{component}"] = value
        for key, reflectance in curves.items():
            row[f"de00_10deg_{key}"] = round(delta_e_2000(reported, lab10(reflectance)), 5)
        for key, values in lab.items():
            for component, value in zip("Lab", values, strict=True):
                row[f"{key}_{component}"] = round(value, 5)
        rows.append(row)
    return rows, spectra, white_layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=MEASUREMENTS)
    parser.add_argument("--results", type=Path, default=HERE / "results", help="Directory with colors.csv and spectra.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/cmyk-layers/yellow")
    args = parser.parse_args()
    rows, spectra, white_layers = compare(args.measurements, args.results)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "yellow.csv", rows)
    write_csv(output / "yellow_spectra.csv", spectra)
    from yellow_plot import plot_yellow
    plot_yellow(rows, spectra, output, white_layers)
    print(f"{white_layers} white layers | mean ΔE00 (display / reflectance) | {output}")
    for method in (*MODEL_COLUMNS, "vox4"):
        display = np.mean([r[f"de00_{method}"] for r in rows])
        spectral = np.mean([r[f"spectral_de00_{method}"] for r in rows]) if method in MODEL_COLUMNS else None
        print(f"{method:8} {display:.3f} /", "—" if spectral is None else f"{spectral:.3f}")


if __name__ == "__main__":
    main()
