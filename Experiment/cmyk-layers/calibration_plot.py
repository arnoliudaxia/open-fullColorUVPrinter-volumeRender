"""两点反射率校准：用未参与拟合的标准朗伯体检验高反端。"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from plot import DARK, GRAY, RULE, _text

BEFORE, AFTER = "#BA500E", "#007C83"


def _curve(pen, xs, ys, color):
    # 图例和光谱共用双倍分辨率画布。参考线留出间隙，重合时仍能看到实测点。
    points = np.rint(2 * np.column_stack((xs, ys))).astype(int)
    if color == DARK:
        for a, b in zip(points, points[1:]):
            for start in (0.10, 0.60):
                p = a + start * (b - a)
                pen.line([tuple(p), tuple(p + 0.30 * (b - a))], color, 7)
    else:
        pen.line(list(map(tuple, points)), color, 9, joint="curve")
        for x, y in points:
            pen.circle((x, y), 12, "white" if color == BEFORE else color, color, 6)


def plot_check(output: Path, wl, before, after, reference, low_ref, de_before, de_after) -> None:
    """输入反射率为 0–1 比例；图中光谱为百分数，差值和 RMSE 为百分点。"""
    spectra = 100 * np.array([before, after, reference], dtype=float)
    errors = spectra[:2] - spectra[2]
    rmse = np.sqrt(np.mean(errors**2, axis=1))
    image = Image.new("RGB", (1800, 1340), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, 64, 64, "标准朗伯体：两点校准检验", 50, bold=True)
    specs = f"{wl[0]:g}–{wl[-1]:g} nm     /     步长 {wl[1] - wl[0]:g} nm     /     {len(wl)} 个波段"
    _text(draw, 1736, 68, specs, 26, GRAY, "rm")

    draw.rounded_rectangle((64, 126, 1736, 230), 14, "#F1F5F8")
    draw.line((900, 148, 900, 208), RULE, 2)
    metrics = [(112, "光谱 RMSE（百分点）", rmse), (948, "色差 ΔE00（D65 / 2°）", (de_before, de_after))]
    for x, label, (a, b) in metrics:
        _text(draw, x, 178, label, 29, bold=True)
        _text(draw, x + 418, 178, f"{a:.3f}", 44, BEFORE, "mm", True)
        _text(draw, x + 548, 178, "→", 38, GRAY, "mm")
        _text(draw, x + 678, 178, f"{b:.3f}", 44, AFTER, "mm", True)

    xs = np.interp(wl, [wl[0], wl[-1]], [146, 1706])

    def grid(top, bottom, lo, hi, step):
        def y(value):
            return bottom - (value - lo) * (bottom - top) / (hi - lo)

        for x, wave in zip(xs[::5], wl[::5]):
            draw.line((x, top, x, bottom), RULE)
            _text(draw, x, bottom + 31, f"{wave:g} nm", 23, GRAY, "mm")
        for tick in range(lo, hi + 1, step):
            draw.line((112, y(tick), 1736, y(tick)), RULE, 2)
            _text(draw, 94, y(tick), str(tick), 24, GRAY, "rm")
        return y

    _text(draw, 64, 286, "反射率（%）", 30, bold=True)
    lo = min(76, int(np.floor(spectra.min() - 0.5)))
    hi = max(93, int(np.ceil(spectra.max() + 0.5)))
    reflectance_y = grid(338, 780, lo, hi, int(np.ceil((hi - lo) / 10)))
    lines = Image.new("RGBA", (2 * image.width, 2 * image.height))
    pen = ImageDraw.Draw(lines)
    legend = [(850, "校准前实测", BEFORE), (1140, "校准后", AFTER), (1390, "高反板标称反射率", DARK)]
    for (x, label, color), values in zip(legend, spectra):
        _curve(pen, [x, x + 38, x + 76], [286] * 3, color)
        _text(draw, x + 96, 286, label, 26)
        _curve(pen, xs, reflectance_y(values), color)
    lines = lines.resize(image.size, Image.Resampling.LANCZOS)
    image.paste(lines, mask=lines)

    _text(draw, 64, 880, "校准后残差（百分点）", 30, bold=True)
    _text(draw, 1736, 880, "校准后反射率 − 高反板标称反射率", 25, GRAY, "rm")
    step = max(1, int(np.ceil(np.abs(errors[1]).max() / 2)))
    residual_y = grid(930, 1130, -2 * step, 2 * step, step)
    zero = residual_y(0)
    for x, y in zip(xs, residual_y(errors[1])):
        draw.rectangle((x - 16, min(y, zero), x + 16, max(y, zero)), AFTER)
    draw.line((112, zero, 1736, zero), GRAY, 3)

    draw.line((64, 1202, 1736, 1202), RULE, 2)
    _text(draw, 64, 1246, "两点拟合", 25, bold=True)
    means = f"高反板和低反板的标称反射率均值分别为 {np.mean(reference):.2%} 和 {np.mean(low_ref):.2%}。"
    _text(draw, 218, 1246, "逐波长用两块板的实测值与标称值拟合。" + means, 25, GRAY)
    _text(draw, 64, 1292, "独立检验", 25, bold=True)
    _text(draw, 218, 1292, "标准朗伯体未参与拟合。以高反板标称光谱为参考，仅检验高反端。", 25, GRAY)
    image.save(output / "validation.png")
