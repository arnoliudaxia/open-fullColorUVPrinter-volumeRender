"""Two-point DS-210 correction, reserving 标准朗伯体 for a repeat measurement check."""

import argparse
import csv
from pathlib import Path

import numpy as np

from prepare_sample import DATA, ROOT, WL
from summarize import lab10, rgb8
from utility.color import delta_e_2000, spectral_reflectance_to_xyz, xyz_to_lab

HIGH = "漫反射硫酸钡朗播体校准板反射率.csv"
LOW = "漫反射硫酸钡朗播体校准板反射率-低反射率版.csv"
CHECK = "标准朗伯体"
BANDS = [f"{w}nm" for w in WL]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, header, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def reference(path):
    # Both certificates include every DS-210 band; no interpolation or extrapolation.
    values = {}
    for row in read(path):
        w = int(row["wavelength_nm"])
        if w in values:
            raise ValueError(f"{path}: duplicate wavelength {w} nm")
        values[w] = float(row["reflectance"])
    missing = set(WL) - values.keys()
    if missing:
        raise ValueError(f"{path}: missing reference bands {sorted(missing)}")
    return np.array([values[w] for w in WL])


def coefficients(low, high, ref_low, ref_high):
    """All inputs, including the returned offset, use 0–1 reflectance units."""
    for pair in ((low, high), (ref_low, ref_high)):
        lo, hi = pair
        if not np.all((0 <= lo) & (lo < hi) & (hi <= 1)):
            raise ValueError("Expected 0 <= low < high <= 1 at every wavelength")
    gain = (ref_high - ref_low) / (high - low)
    return gain, ref_low - gain * low


def check_metrics(values, target):
    diff = values - target
    labs = [xyz_to_lab(spectral_reflectance_to_xyz(WL, r)) for r in (values, target)]
    return (100 * values.mean(), 100 * diff.mean(), 100 * np.sqrt(np.mean(diff**2)),
            delta_e_2000(*labs), delta_e_2000(lab10(values), lab10(target)))


def calibrate(data_dir, output):
    rows = read(data_dir / DATA.name)
    names = [row["name"] for row in rows]
    for name in ("高反", "低反", CHECK):
        if names.count(name) != 1:
            raise ValueError(f"Expected exactly one {name!r}, found {names.count(name)}")
    raw = np.array([[float(row[key]) for key in BANDS] for row in rows]) / 100
    if not np.all((raw > 0) & (raw <= 1)):
        raise ValueError("Expected valid DS-210 percentages in all 400–700 nm bands")
    low, high = raw[names.index("低反")], raw[names.index("高反")]
    ref_low, ref_high = reference(data_dir / LOW), reference(data_dir / HIGH)
    gain, offset = coefficients(low, high, ref_low, ref_high)
    corrected = raw * gain + offset
    for name, target in (("高反", ref_high), ("低反", ref_low)):
        np.testing.assert_allclose(corrected[names.index(name)], target, atol=1e-12, rtol=0)

    # Preserve the affine estimates, even negative ones. Do not present a clipped
    # spectrum as an observation or copy uncorrected instrument Lab into the output.
    estimates, flags = [], []
    for name, sample, result in zip(names, raw, corrected, strict=True):
        outside = (result < 0) | (result > 1)
        below, above = sample < low, sample > high
        lab, color = ("", "", ""), ""
        if not outside.any():
            lab = np.round(lab10(result), 6)
            color = "#%02X%02X%02X" % tuple(rgb8(spectral_reflectance_to_xyz(WL, result)))
        estimates.append([name, *lab, *np.round(result * 100, 9), color,
                          int(below.sum()), int(above.sum()), int(outside.sum())])
        for i in np.flatnonzero(below | above):
            flags.append([name, WL[i], "below_low" if below[i] else "above_high",
                          round(100 * sample[i], 6), round(100 * result[i], 9), bool(outside[i])])

    idx = names.index(CHECK)
    before, after = raw[idx], corrected[idx]
    metrics = [check_metrics(r, ref_high) for r in (before, after)]
    output.mkdir(parents=True, exist_ok=False)
    write(output / "calibrated.csv", ["name", "L", "a", "b", *BANDS, "hex_d65_2deg",
                                      "below_low_count", "above_high_count", "unphysical_count"], estimates)
    write(output / "extrapolation.csv", ["name", "wavelength_nm", "range", "raw_pct",
                                         "calibrated_pct", "unphysical"], flags)
    write(output / "coefficients.csv", ["wavelength_nm", "low_measured", "high_measured", "low_reference",
                                        "high_reference", "gain", "offset_fraction"],
          zip(WL, low, high, ref_low, ref_high, gain, offset, strict=True))
    write(output / "validation.csv", ["wavelength_nm", "reference_pct", "before_pct", "after_pct",
                                     "before_error_pp", "after_error_pp"],
          zip(WL, 100*ref_high, 100*before, 100*after, 100*(before-ref_high), 100*(after-ref_high), strict=True))
    write(output / "metrics.csv", ["stage", "mean_pct", "bias_pp", "rmse_pp", "de00_d65_2deg", "de00_d65_10deg"],
          [[label, *m] for label, m in zip(("before", "after"), metrics, strict=True)])
    print(f"{len(rows)} spectra, {len(flags)} extrapolated values, {sum(f[-1] for f in flags)} outside [0,1]")
    for stage, (mean, bias, rmse, de2, de10) in zip(("before", "after"), metrics, strict=True):
        print(f"{CHECK} {stage}: mean {mean:.3f}%, bias {bias:+.3f} pp, RMSE {rmse:.3f} pp, "
              f"ΔE00 2° {de2:.3f} / 10° {de10:.3f}")
    return before, after, ref_high, ref_low, metrics[0][3], metrics[1][3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA.parent)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/ds210-two-point")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new --output-dir to preserve earlier measurements")
    results = calibrate(args.data_dir, args.output_dir)
    from calibration_plot import plot_check
    plot_check(args.output_dir, WL, *results)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
