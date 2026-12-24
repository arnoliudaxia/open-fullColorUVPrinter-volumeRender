"""Build the offline training-set report from <out>/fit.npz, without running the fit."""

import argparse
import csv
from functools import cache
import json
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message='.*"Matplotlib" related API features are not available.*')
    import colour


HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "config/光谱数据"
WL = np.arange(400, 701, 10)
METHODS = ("measured", "before", "after")
GROUPS = {"YW": "黄覆白", "MW": "红覆白", "CW": "蓝覆白", "C+W": "蓝白混合",
          "W": "纯白", "C": "纯蓝", "K": "纯黑"}


def load_fit(path):
    with np.load(path, allow_pickle=False) as data:
        names = data["names"]
        if names.ndim != 1 or names.dtype.kind != "U" or not names.size or len(set(names)) != names.size:
            raise ValueError("names must be a nonempty vector of unique Unicode sample names")
        if not np.array_equal(data["wl"], WL):
            raise ValueError("Expected 400–700 nm at 10 nm intervals")
        shape = (names.size, WL.size)
        arrays = {}
        shapes = {"n": WL.shape, "g": (), "alternatives": (None, *shape)}
        for key in (*METHODS, "mc_se", *shapes):
            a = np.asarray(data[key], dtype=float)
            expected = shapes.get(key, shape)
            valid = a.ndim == len(expected) and all(y is None or x == y for x, y in zip(a.shape, expected))
            if not a.size or not valid or not np.isfinite(a).all():
                raise ValueError(f"Invalid {key}: expected finite nonempty {expected}, got {a.shape}")
            arrays[key] = a
    if not np.all((0 <= arrays["measured"]) & (arrays["measured"] <= 1)):
        raise ValueError("Expected measured reflectance fractions in [0, 1], not percentages")
    if (arrays["mc_se"] < 0).any() or (arrays["n"] <= 0).any():
        raise ValueError("Expected non-negative MC standard errors and positive refractive indices")
    return names.tolist(), arrays


def references(names):
    config = json.loads((CONFIG / "色差仪光谱.layers.json").read_text(encoding="utf-8"))
    samples = config["samples"]
    if missing := set(names) - samples.keys():
        raise ValueError(f"Unknown layer descriptions: {sorted(missing)}")
    lab = {}
    with (CONFIG / config["source_csv"]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["name"]
            if name not in names:
                continue
            if name in lab:
                raise ValueError(f"Duplicate instrument reading: {name}")
            lab[name] = [float(row[k]) for k in "Lab"]
    if missing := set(names) - lab.keys():
        raise ValueError(f"Missing instrument Lab: {sorted(missing)}")
    return samples, lab


def group_key(sample):
    # Distinguish a uniform C+W blend from two separate C and W layers.
    return "".join("+".join(sorted(layer["fractions"])) for layer in sample["layers"])


@cache
def weights(observer):
    w = colour.MSDS_CMFS[observer][WL] * colour.SDS_ILLUMINANTS["D65"][WL][:, None]
    # Same 2° trapezoid as utility.color.spectral_reflectance_to_xyz, but
    # vectorized and without clamping noisy simulations to the display gamut.
    # For DS-210 use the rectangular 10° sum from cmyk-layers/summarize.py.
    if observer.startswith("CIE 1931"):
        w[[0, -1]] *= 0.5
    return w / w[:, 1].sum()


def colors(spectra):
    obs2, obs10 = "CIE 1931 2 Degree Standard Observer", "CIE 1964 10 Degree Standard Observer"
    xyz = spectra @ weights(obs2)
    lab = colour.XYZ_to_Lab(xyz, illuminant=colour.CCS_ILLUMINANTS[obs2]["D65"])
    lab10 = colour.XYZ_to_Lab(spectra @ weights(obs10), illuminant=colour.CCS_ILLUMINANTS[obs10]["D65"])
    rgb = np.rint(np.clip(colour.XYZ_to_sRGB(xyz), 0, 1) * 255).astype(int)
    return {m: {"lab": lab[i].tolist(), "lab10": lab10[i].tolist(), "hex": "#%02X%02X%02X" % tuple(rgb[i])}
            for i, m in enumerate(METHODS)}


def build(path):
    names, data = load_fit(path)
    samples, lab = references(names)
    n, alternatives = data["n"], data["alternatives"]
    r0 = ((n - 1) / (n + 1)) ** 2
    curves = np.stack([data[m] for m in METHODS], axis=1)
    below = data["measured"] < r0
    rows = []
    for i, name in enumerate(names):
        swatches = colors(curves[i])
        for swatch in swatches.values():
            swatch["instrument_de"] = float(colour.delta_E(lab[name], swatch["lab10"], method="CIE 2000"))
        sample = samples[name]
        rows.append(dict(name=name, group=GROUPS[group_key(sample)], instrument=lab[name], colors=swatches,
                         backing=sample["backing"], layers=sample["layers"][0]["count"]))
    de = np.array([[colour.delta_E(row["colors"]["measured"]["lab"], row["colors"][m]["lab"], method="CIE 2000")
                    for m in METHODS[1:]] for row in rows])

    def summary(ids):
        # Pool squared residuals, NOT group mean spectra. For the envelope,
        # aggregate each complete solution before reducing across solutions.
        selected = curves[ids]
        avg = selected.mean(axis=0)
        runs = alternatives[:, ids].mean(axis=1)
        se = data["mc_se"][ids]
        return dict(zip(METHODS, avg.tolist()), low=runs.min(axis=0).tolist(), high=runs.max(axis=0).tolist(),
                    se=se.mean(axis=0).tolist(), se_mean=float(se.mean()), se_max=float(se.max()),
                    below=int(below[ids].sum()), count=len(ids), de=de[ids].mean(axis=0).tolist(),
                    rmse=np.sqrt(np.mean((selected[:, 1:] - selected[:, :1]) ** 2, axis=(0, 2))).tolist())

    for i, row in enumerate(rows):
        row.update(summary([i]))
    groups = []
    order = {label: i for i, label in enumerate(GROUPS.values())}
    for label in ("全部", *order):
        ids = [i for i, row in enumerate(rows) if label == "全部" or row["group"] == label]
        if ids:
            ids.sort(key=lambda i: (order[rows[i]["group"]], rows[i]["layers"], rows[i]["backing"]))
            group = dict(name=label, ids=ids, **summary(ids))
            group["colors"] = colors(np.array([group[m] for m in METHODS]))
            groups.append(group)
    return dict(wl=WL.tolist(), n=n.tolist(), r0=r0.tolist(), g=float(data["g"]), runs=len(alternatives),
                rows=rows, groups=groups)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tables(out, report):
    metrics, spectra = [], []
    for row in report["rows"]:
        record = dict(name=row["name"], group=row["group"], rmse_before=row["rmse"][0], rmse_after=row["rmse"][1],
                      de00_before=row["de"][0], de00_after=row["de"][1], mc_se_mean=row["se_mean"],
                      mc_se_max=row["se_max"], bands_below_r0=row["below"])
        record.update(zip((f"instrument_{c}" for c in "Lab"), row["instrument"]))
        for method, swatch in row["colors"].items():
            record[f"{method}_hex"] = swatch["hex"]
            for key, deg in (("lab", 2), ("lab10", 10)):
                for c, value in zip("Lab", swatch[key], strict=True):
                    record[f"{method}_{c}_d65_{deg}deg"] = value
            record[f"{method}_de00_vs_instrument_d65_10deg"] = swatch["instrument_de"]
        metrics.append(record)
        for k, wl in enumerate(report["wl"]):
            spectra.append(dict(name=row["name"], group=row["group"], wavelength_nm=wl,
                                **{m: row[m][k] for m in METHODS}, mc_se=row["se"][k],
                                alternative_min=row["low"][k], alternative_max=row["high"][k],
                                n=report["n"][k], r0=report["r0"][k]))
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "spectra.csv", spectra)


@cache
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"NotoSansCJK-{weight}.ttc", size, index=2)


def overview(path, report):
    total, *groups = report["groups"]
    rows = report["rows"]
    ink, muted, teal, orange = "#123347", "#506778", "#00766B", "#B7511C"
    line, paper = "#D9E4E8", "#F3F7F8"
    end = 389 + 99 * len(groups)
    image = Image.new("RGB", (1720, end + 148), paper)
    d = ImageDraw.Draw(image)

    def text(x, y, value, size=26, color=ink, bold=False, anchor="lm"):
        d.text((x, y), value, fill=color, font=font(size, bold), anchor=anchor)

    text(54, 61, "材料光谱联合拟合", 50, bold=True)
    d.rounded_rectangle((492, 32, 724, 94), 15, "#DCEFEB")
    text(608, 61, "训练集回查", 30, teal, True, "mm")
    text(1666, 64, f"{len(rows)} 个样品    /    31 波段    /    400–700 nm    /    全局 g = {report['g']:.4f}", 28, muted, anchor="rm")
    for i, (key, title, factor) in enumerate((("rmse", "光谱 RMSE  ·  百分点", 100), ("de", "平均色差 ΔE00  ·  D65 / 2°", 1))):
        x = 52 + i * 820
        a, b = total[key]
        better = sum(row[key][1] < row[key][0] for row in rows)
        d.rounded_rectangle((x, 130, x + 796, 292), 20, "white", line, 2)
        text(x + 30, 170, title, 27, bold=True)
        text(x + 30, 237, f"{a*factor:.2f}", 54, orange, True)
        text(x + 226, 237, "→", 42, muted)
        text(x + 308, 237, f"{b*factor:.2f}", 54, teal, True)
        text(x + 762, 236, f"{better} / {len(rows)} 个样品降低", 25, muted, anchor="rm")
    d.rounded_rectangle((52, 314, 1668, end), 20, "white", line, 2)
    text(82, 352, "结构 / 数量", bold=True)
    for x, label, color in ((365, "实测", ink), (555, "拟合前", orange), (745, "拟合后", teal)):
        text(x, 352, label, color=color, bold=True, anchor="mm")
    for x, label in ((888, "RMSE（百分点）"), (1294, "平均 ΔE00")):
        text(x, 352, label, bold=True)
    for i, group in enumerate(groups):
        y = 389 + 99 * i
        d.line((78, y, 1642, y), line, 2)
        text(82, y + 48, group["name"], 29, bold=True)
        text(247, y + 48, str(group["count"]), 24, muted, anchor="rm")
        for col, method in enumerate(METHODS):
            x = 282 + col * 190
            for j, idx in enumerate(group["ids"]):
                x0, x1 = (x + round(166 * k / group["count"]) for k in (j, j + 1))
                d.rectangle((x0, y + 22, x1 - 2, y + 76), rows[idx]["colors"][method]["hex"])
        for x, key, scale in ((888, "rmse", 100), (1294, "de", 1)):
            peak = max(max(g[key]) for g in groups) or 1
            for j, (val, color) in enumerate(zip(group[key], (orange, teal))):
                cy = y + 32 + 35 * j
                d.rectangle((x, cy - 6, x + 222, cy + 6), "#EAF0F2")
                if val > 0:
                    d.rectangle((x, cy - 6, x + round(222 * val / peak), cy + 6), color)
                text(x + 338, cy - 2, f"{val*scale:.2f}", 27, color, True, "rm")
    text(58, end + 43, "每组色带中的每格代表一个样品，三列顺序相同。橙色为拟合前，绿色为拟合后。RMSE 池化样品与波段，ΔE00 按样品取均值。", 23, muted)
    text(58, end + 92, "拟合前使用相同新边界与当前参数（g = 0.5），不是旧场景。色差未裁剪，仅色卡转为 sRGB。训练集结果不代表泛化能力。", 23, muted)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Directory containing fit.npz")
    out = parser.parse_args().out
    report = build(out / "fit.npz")
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (HERE / "report.html.in").read_text(encoding="utf-8")
    overview(out / "overview.png", report)
    tables(out, report)
    (out / "report.html").write_text(template.replace("__REPORT_DATA__", payload), encoding="utf-8")
    print(f"{out}: report.html, overview.png, metrics.csv, spectra.csv")


if __name__ == "__main__":
    main()
