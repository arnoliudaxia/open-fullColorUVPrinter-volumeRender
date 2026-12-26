"""CMYK 单墨叠层实验：显示色卡与同口径色差。"""

import csv
from functools import cache
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

INKS = {"C": "青色", "M": "品红", "Y": "黄色", "K": "黑色"}
LAYERS = (10, 20, 30, 40, 50)
METHODS = ("URU", "Render", "Vox4")
PAIRS = (("半球", "URU", "Render 积分", "hemi"), ("法线", "UR1", "Render 正视", "render"))
DARK, GRAY, RULE = "#182331", "#516071", "#D8DFE6"


@cache
def _font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"NotoSansCJK-{weight}.ttc", size, index=2)  # 简体中文


def _text(draw, x, y, value, size, color=DARK, anchor="lm", bold=False):
    draw.text((x, y), value, fill=color, font=_font(size, bold), anchor=anchor)


def _page(title, white_layers, footer, notes):
    image = Image.new("RGB", (1800, footer + 44 * len(notes) + 54), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, 64, 68, title, 50, bold=True)
    specs = f"50 × 50 mm     /     14 µm/层     /     白墨基底 {white_layers} 层"
    _text(draw, 1736, 72, specs, 27, GRAY, "rm")
    for y in (132, footer):
        draw.line((64, y, 1736, y), RULE, 2)
    for i, (name, note) in enumerate(notes):
        y = footer + 46 + i * 44
        _text(draw, 64, y, name, 24, bold=True)
        _text(draw, 236, y, note, 24, GRAY)
    return image, draw


def _contrast(hex_color):
    # 在 sRGB 线性亮度下选对比度更高的黑字或白字。
    def linear(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c / 255) for c in bytes.fromhex(hex_color[1:]))
    return "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.179 else "white"


def _ink(draw, ink, center):
    _text(draw, 124, center - 24, ink, 58, anchor="mm", bold=True)
    _text(draw, 124, center + 38, INKS[ink], 26, GRAY, "mm")


def _comparison(rows, white_layers):
    notes = [
        ("URU", "Adding–Doubling，上半球积分反射率。仅此法与体渲染共用 g = 0.4、n = 1.45。"),
        ("Render", "体渲染。从 +Z 侧近法线观察上表面，上方为均匀漫射 D65 光源，未启用自动曝光。"),
        ("Vox4", "独立标定的相机预览（v1_black_camera），显示曝光固定。黑背景仅位于白墨层下方。"),
    ]
    image, draw = _page("CMYK 单墨色卡对照", white_layers, 1214, notes)
    _text(draw, 124, 172, "油墨", 25, GRAY, "mm")
    _text(draw, 210, 172, "方法", 25, GRAY)
    for j, layers in enumerate(LAYERS):
        _text(draw, 480 + j * 280, 172, f"{layers} 层 · {layers * 0.014:.2f} mm", 25, GRAY, "mm")

    for i, ink in enumerate(INKS):
        top = 210 + i * 248
        _ink(draw, ink, top + 114)
        for k, method in enumerate(METHODS):
            y = top + k * 76
            _text(draw, 210, y + 38, method, 27, bold=True)
            for j, layers in enumerate(LAYERS):
                x = 344 + j * 280
                color = rows[ink, layers][f"{method.lower()}_hex"].upper()
                draw.rectangle((x, y, x + 271, y + 75), color)
                _text(draw, x + 136, y + 38, color, 29, _contrast(color), "mm")
    return image


def _normal(rows, white_layers):
    notes = [
        ("半球", "加倍法 URU 对比体渲染半球积分。体渲染额外采样 8 个视角，按出射余弦加权积分。"),
        ("法线", "加倍法 UR1 对比体渲染正视。正视从 +Z 侧近法线观察上表面。"),
        ("实验条件", "g = 0.4，n = 1.45。体渲染上方为均匀漫射 D65 光源，未启用自动曝光。"),
    ]
    image, draw = _page("加倍法与体渲染：相同观察条件下的色差", white_layers, 1236, notes)
    errors = {}
    for k, (view, model, _, ref) in enumerate(PAIRS):
        key = f"spectral_de00_{model.lower()}_{ref}"
        values = {(ink, n): float(rows[ink, n][key]) for ink in INKS for n in LAYERS}
        errors[model] = values
        x = 64 + k * 420
        _text(draw, x, 181, f"{view}平均 ΔE00", 27, GRAY)
        _text(draw, x + 194, 181, f"{mean(values.values()):.3f}", 37, bold=True)
    _text(draw, 1736, 181, "由反射光谱统一计算 D65 色差，未经 sRGB 裁剪与量化", 26, GRAY, "rm")
    draw.line((64, 226, 1736, 226), RULE, 2)
    _text(draw, 124, 257, "油墨", 24, GRAY, "mm")
    _text(draw, 232, 257, "观测", 24, GRAY, "mm")
    _text(draw, 314, 257, "方法", 24, GRAY)
    for j, layers in enumerate(LAYERS):
        _text(draw, 593 + j * 252, 257, f"{layers} 层", 26, GRAY, "mm")

    # 两种观测共用色差标尺，每对色块直接相接。
    peak = max(max(values.values()) for values in errors.values()) or 1
    for i, ink in enumerate(INKS):
        top = 288 + i * 236
        _ink(draw, ink, top + 104)
        if i:
            draw.line((64, top - 14, 1736, top - 14), RULE, 2)
        for k, (view, model, label, ref) in enumerate(PAIRS):
            y = top + k * 108
            _text(draw, 232, y + 50, view, 26, anchor="mm", bold=True)
            _text(draw, 314, y + 25, model, 24)
            _text(draw, 314, y + 75, label, 24)
            for j, layers in enumerate(LAYERS):
                x = 476 + j * 252
                row = rows[ink, layers]
                draw.rectangle((x, y, x + 141, y + 49), row[f"{model.lower()}_hex"])
                draw.rectangle((x, y + 50, x + 141, y + 99), row[f"{ref}_hex"])
                value = errors[model][ink, layers]
                _text(draw, x + 194, y + 39, f"{value:.3f}", 26, anchor="mm", bold=True)
                draw.line((x + 154, y + 69, x + 234, y + 69), RULE, 6)
                if value:
                    draw.line((x + 154, y + 69, x + 154 + round(80 * value / peak), y + 69), GRAY, 6)
    return image


def plot(output: Path, white_layers: int) -> None:
    """读取 output/colors.csv，在同一目录生成 comparison.png 和 normal.png。"""
    with (output / "colors.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = {(row["ink"], int(row["layers"])): row for row in csv.DictReader(file)}
    _comparison(rows, white_layers).save(output / "comparison.png")
    _normal(rows, white_layers).save(output / "normal.png")
