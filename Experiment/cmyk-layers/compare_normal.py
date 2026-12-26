"""Compare one completed normal-view render with its named DS-210 measurement."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from prepare_sample import DATA, WL, measurement
from plot import DARK, GRAY, RULE, _contrast, _text
from summarize import display_lab, lab10, read_spectrum, rgb8
from utility.color import delta_e_2000, spectral_reflectance_to_xyz, xyz_to_lab


def compare(folder, measurements):
    sample = json.loads((folder / "sample.json").read_text())
    ref = measurement(measurements, sample["name"])
    render = folder / "render"
    run = json.loads((render / "run_metadata.json").read_text())
    light, = run["lighting_per_view"]
    if run["light"] != "area" or light["environment_scale"] or light["effective_scale"] != 1:
        raise ValueError("Expected unit D65 illumination from above, with no environment light")
    np.testing.assert_allclose(run["geometry"]["extent_mm_xyz"], sample["extent_mm"])
    native_xyz, prediction = read_spectrum(render, WL, center=True)
    measured = np.array(ref["reflectance"])
    residual = prediction - measured
    # Match the renderer for displayed RGB. For unclipped Lab, integrate both
    # reflectances against the same tabulated D65 rather than band averages.
    rgb = rgb8(native_xyz)
    lab = xyz_to_lab(spectral_reflectance_to_xyz(WL, prediction))
    worst = int(np.argmax(abs(residual)))
    metrics = {
        "sample": sample["name"], "fractions": sample["fractions"], "extent_mm": sample["extent_mm"],
        "measured": {k: ref[k] for k in ("srgb8", "hex", "lab_d65_2deg", "instrument_lab")},
        "render": {"srgb8": rgb.tolist(), "hex": "#%02X%02X%02X" % tuple(rgb),
                   "lab_d65_2deg": lab, "lab_d65_10deg": lab10(prediction).tolist()},
        "de00_d65_2deg": delta_e_2000(ref["lab_d65_2deg"], lab),
        "de00_display": delta_e_2000(display_lab(ref["srgb8"]), display_lab(rgb)),
        "de00_instrument_10deg": delta_e_2000(ref["instrument_lab"], lab10(prediction)),
        "rmse": float(np.sqrt(np.mean(residual**2))), "bias": float(residual.mean()),
        "largest_error_nm": int(WL[worst]), "largest_error_signed": float(residual[worst]),
    }
    return metrics, measured, prediction


def chart(metrics, measured, prediction):
    image = Image.new("RGB", (1560, 1080), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, 64, 62, metrics["sample"], 48, bold=True)
    extent = " × ".join(f"{mm:g}" for mm in metrics["extent_mm"])
    _text(draw, 1496, 64, f"{extent} mm    /    D65 · 2°    /    400–700 nm", 25, GRAY, "rm")
    series = [("measured", "色差仪实测", measured, "#126BB2"),
              ("render", "Render 正视", prediction, "#D45414")]
    for i, (key, label, _, line) in enumerate(series):
        x = 64 + i * 716
        color = metrics[key]["hex"]
        fg = _contrast(color)
        draw.rectangle((x, 120, x + 715, 324), color)
        _text(draw, x + 38, 177, label, 29, fg, bold=True)
        _text(draw, x + 38, 258, color, 48, fg, bold=True)
        _text(draw, x + 675, 259, "RGB " + str(tuple(metrics[key]["srgb8"])), 29, fg, "rm")
        lx = 1030 + 229 * i
        draw.line((lx, 494, lx + 60, 494), line, 6)
        _text(draw, lx + 77, 494, label, 23)
    for i, (label, value) in enumerate([
        ("光谱 ΔE00", f"{metrics['de00_d65_2deg']:.2f}"),
        ("显示 ΔE00", f"{metrics['de00_display']:.2f}"),
        ("反射率 RMSE", f"{100 * metrics['rmse']:.2f} 个百分点"),
        ("平均偏差", f"{100 * metrics['bias']:+.2f} 个百分点"),
    ]):
        x = (64, 385, 690, 1110)[i]
        _text(draw, x, 386, label, 25, GRAY)
        _text(draw, x + (190 if i == 2 else 150), 385, value, 30, bold=True)
    draw.line((64, 441, 1496, 441), RULE, 2)
    _text(draw, 64, 494, "反射率（%）", 28, bold=True)
    ymax = max(10, int(np.ceil(max(measured.max(), prediction.max()) * 10)) * 10)
    for p in np.linspace(0, ymax, 7):
        y = round(930 - 380 * p / ymax)
        draw.line((130, y, 1470, y), RULE, 2)
        _text(draw, 111, y, f"{p:.3g}", 23, GRAY, "rm")
    xs = np.linspace(130, 1470, len(WL))
    for x, wl in zip(xs[::5], WL[::5], strict=True):
        draw.line((x, 550, x, 930), RULE)
        _text(draw, x, 964, str(wl), 23, GRAY, "mm")
    for _, _, curve, line in series:
        points = list(zip(xs, 930 - 38000 * curve / ymax, strict=True))
        draw.line(points, line, 5, joint="curve")
        for x, y in points:
            draw.ellipse((x-5, y-5, x+5, y+5), line)
    _text(draw, 64, 1030, "偏差 = Render 正视 − 实测。光谱色差在 sRGB 裁剪前计算。", 23, GRAY)
    _text(draw, 1496, 1030, "波长（nm）", 23, GRAY, "rm")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Prepared sample directory with a render/ subdirectory")
    parser.add_argument("--measurements", type=Path, default=DATA)
    args = parser.parse_args()
    metrics, measured, prediction = compare(args.folder, args.measurements)
    with (args.folder / "spectra.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["wavelength_nm", "measured", "render_normal", "render_minus_measured_pp"])
        for wl, m, r in zip(WL, measured, prediction, strict=True):
            writer.writerow([wl, f"{m:.8f}", f"{r:.8f}", f"{100*(r-m):.6f}"])
    report = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    (args.folder / "metrics.json").write_text(report + "\n", encoding="utf-8")
    chart(metrics, measured, prediction).save(args.folder / "comparison.png")
    print(report)


if __name__ == "__main__":
    main()
