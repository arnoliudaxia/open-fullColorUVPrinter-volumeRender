"""黄墨覆白：实测与模型的显示色、反射光谱对照。"""

from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw

from plot import DARK, GRAY, RULE, _contrast, _page, _text

METHODS = {"measured": "实测", "uru": "URU", "render": "Render 正视", "hemi": "Render 积分", "vox4": "Vox4"}
INK = {"measured": DARK, "uru": "#1264C5", "render": "#D65C0A", "hemi": "#A32984"}


def _cards(colors, white_layers):
    notes = [
        ("颜色来源", "实测色由原始反射光谱按 D65 / 2° 重算，Vox4 取自相机预览。"),
        ("显示色差", "各方法的 8 bit sRGB 显示色与同层数实测色比较，右列为五档 ΔE00 的平均值。"),
    ]
    image, draw = _page("黄墨叠层：显示色卡", white_layers, 972, notes)
    _text(draw, 64, 172, "方法", 25, GRAY)
    _text(draw, 1650, 172, "平均 ΔE00", 25, GRAY, "mm")
    for j, row in enumerate(colors):
        n = row["layers"]
        _text(draw, 415 + j * 254, 172, f"{n} 层 · {n * 0.014:.2f} mm", 24, GRAY, "mm")

    for i, (key, label) in enumerate(METHODS.items()):
        y = 284 + i * 144
        _text(draw, 64, y, label, 28, bold=True)
        error = f"de00_{key}"
        avg = f"{mean(row[error] for row in colors):.2f}" if i else "—"
        _text(draw, 1650, y, avg, 32, DARK if i else GRAY, "mm", bold=True)
        for j, row in enumerate(colors):
            x = 415 + j * 254
            color = row[f"{key}_hex"].upper()
            fg = _contrast(color)
            draw.rectangle((x - 126, y - 72, x + 125, y + 71), color)
            _text(draw, x, y - 20 if i else y, color, 31, fg, "mm", bold=True)
            if i:
                _text(draw, x, y + 25, f"ΔE00  {row[error]:.2f}", 24, fg, "mm")
    return image


def _curve(pen, key, points):
    # 曲线和图例在双倍分辨率的透明图层上绘制，缩小后抗锯齿。
    points = [(round(2 * x), round(2 * y)) for x, y in points]
    color = INK[key]
    if key == "hemi":
        # 每段虚线以奇数采样点为中心，给几乎重合的 URU 圆点留出间隙。
        for a, b, c in zip(points[::2], points[1::2], points[2::2]):
            left = tuple((u + v) // 2 for u, v in zip(a, b))
            right = tuple((u + v) // 2 for u, v in zip(b, c))
            pen.line([left, b, right], color, 10, joint="curve")
    else:
        pen.line(points, color, 4 if key == "uru" else 9, joint="curve")
        if key == "uru":
            for x, y in points[::2]:
                pen.ellipse((x - 10, y - 10, x + 10, y + 10), color)


def _panel(draw, pen, x, y, layers, samples):
    _text(draw, x, y, f"{layers} 层", 30, bold=True)
    _text(draw, x + 104, y, f"{layers * 0.014:.2f} mm", 23, GRAY)
    x, y = x + 50, y + 56
    for p in range(0, 101, 20):
        py = y + 300 - 3 * p
        draw.line((x, py, x + 450, py), RULE, 2)
        _text(draw, x - 12, py, str(p), 21, GRAY, "rm")
    waves = [s["wavelength_nm"] for s in samples]
    xs = [x + 450 * (w - waves[0]) / (waves[-1] - waves[0]) for w in waves]
    for px, w in zip(xs[::5], waves[::5]):
        draw.line((px, y, px, y + 300), RULE)
        _text(draw, px, y + 326, str(w), 21, GRAY, "mm")
    for key in ("measured", "render", "uru", "hemi"):
        _curve(pen, key, [(px, y + 300 * (1 - s[key])) for px, s in zip(xs, samples)])


def _table(draw, x, y, colors):
    _text(draw, x, y, "光谱 ΔE00 · 相对实测", 30, bold=True)
    _text(draw, x + 44, y + 64, "黄墨", 22, GRAY, "mm")
    draw.line((x, y + 90, x + 520, y + 90), RULE, 2)
    draw.rectangle((x, y + 330, x + 520, y + 382), "#EEF3F8")
    for i, row in enumerate(colors):
        _text(draw, x + 44, y + 114 + i * 48, f"{row['layers']} 层", 23, GRAY, "mm")
    _text(draw, x + 44, y + 356, "平均", 23, anchor="mm", bold=True)
    for j, key in enumerate(("uru", "render", "hemi")):
        cx = x + 150 + j * 146
        _text(draw, cx, y + 64, METHODS[key], 22, INK[key], "mm", bold=True)
        values = [row[f"spectral_de00_{key}"] for row in colors]
        for i, value in enumerate(values):
            _text(draw, cx, y + 114 + i * 48, f"{value:.3f}", 24, anchor="mm")
        _text(draw, cx, y + 356, f"{mean(values):.3f}", 24, anchor="mm", bold=True)


def _spectra(colors, spectra, white_layers):
    notes = [
        ("光谱色差", "由未裁剪的反射光谱统一按 D65 / 2° 计算 ΔE00，不经过 sRGB 裁剪或量化。"),
        ("Vox4", "相机预览没有可与实测直接比较的反射光谱。"),
    ]
    image, draw = _page("黄墨叠层：反射光谱", white_layers, 1144, notes)
    lines = Image.new("RGBA", (image.width * 2, image.height * 2))
    pen = ImageDraw.Draw(lines)
    for x, key in zip((64, 256, 448, 730), INK):
        _curve(pen, key, [(x + i * 15, 181) for i in range(5)])
        _text(draw, x + 80, 181, METHODS[key], 26)
    _text(draw, 1736, 181, "横轴：波长（nm）     纵轴：反射率（%）", 24, GRAY, "rm")
    for i, row in enumerate(colors):
        n = row["layers"]
        samples = [s for s in spectra if s["layers"] == n]
        _panel(draw, pen, 64 + i % 3 * 576, 260 + i // 3 * 448, n, samples)
    lines = lines.resize(image.size, Image.Resampling.LANCZOS)
    image.paste(lines, mask=lines)
    _table(draw, 1216, 708, colors)
    return image


def plot_yellow(colors, spectra, output: Path, white_layers: int) -> None:
    """在已创建的 output 目录生成黄墨显示色卡与反射光谱图。"""
    _cards(colors, white_layers).save(output / "yellow.png")
    _spectra(colors, spectra, white_layers).save(output / "yellow_spectra.png")
