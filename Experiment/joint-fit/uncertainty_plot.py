"""从 diagnostics.npz 绘制联合拟合结果；不运行拟合，也不重新估计噪声或秩。"""

import argparse
from functools import cache
from math import ceil, floor, hypot
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DARK, GRAY, GRID = "#153448", "#506878", "#DCE6EB"
TEAL, BAND, TINT = "#006F69", "#B6E4DE", "#EAF6F4"
ORANGE, AMBER = "#BF5013", "#85400E"
INKS = {
    "C": ("青墨", "#007CA8"), "M": ("品红", "#B13672"),
    "Y": ("黄墨", "#F5C84B"), "K": ("黑墨", "#203547"), "W": ("白墨", "white"),
}
SV_COLORS = ("#163A73", "#2264AC", "#3D91CC", "#045953", "#00857A", "#38AB93",
             "#5D3280", "#8952A0", "#AF78BF", "#697B8B", "#8497A7", "#A1AFBC")
WIDTH = 2160


@cache
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"NotoSansCJK-{weight}.ttc", 2 * size, index=2)


def points(coords):
    return [(round(2 * x), round(2 * y)) for x, y in coords]


class Figure:
    """统一用成图像素定位，在双倍画布绘制后抗锯齿缩放。"""

    def __init__(self, height, title, meta):
        self.size = WIDTH, height
        self.image = Image.new("RGB", (2 * WIDTH, 2 * height), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.text(68, 65, title, 52, bold=True)
        self.text(WIDTH - 68, 69, meta, 27, GRAY, "rm")

    def text(self, x, y, label, size=26, color=DARK, anchor="lm", bold=False):
        self.draw.text((2 * x, 2 * y), str(label), color, font(size, bold), anchor=anchor)

    def box(self, x0, y0, x1, y1, color, radius=0, outline=None):
        self.draw.rounded_rectangle(points([(x0, y0), (x1, y1)]), 2 * radius,
                                    fill=color, outline=outline, width=3)

    def line(self, coords, color=GRID, width=1.5, dashed=False):
        pts = points(coords)
        if not dashed:
            self.draw.line(pts, color, round(2 * width), joint="curve")
            return
        # 按弧长而非采样点划分虚线，陡峭处也保持相同的虚线节距。
        phase = 0.0
        for (x, y), (u, v) in zip(pts, pts[1:]):
            length = hypot(u - x, v - y)
            if not length:
                continue
            start = -phase
            while start < length:
                end = min(start + 22, length)
                if end > 0:
                    segment = [(x + (u - x) * t / length, y + (v - y) * t / length)
                               for t in (max(start, 0), end)]
                    self.draw.line(segment, color, round(2 * width))
                start += 36
            phase = (phase + length) % 36

    def dot(self, x, y, hollow=False):
        r = 6 if hollow else 4
        self.draw.ellipse(points([(x - r, y - r), (x + r, y + r)]),
                          "white" if hollow else TEAL, TEAL, width=5)

    def note(self, y, heading, text):
        self.box(64, y - 39, WIDTH - 64, y + 39, "#FFF4E7", 12)
        self.text(92, y, heading, 27, AMBER, bold=True)
        self.text(315, y, text, 26, AMBER)

    def save(self, path):
        self.image.resize(self.size, Image.Resampling.LANCZOS).save(path)
        print(path)


def wavelengths(fig, wl, left, right, top, bottom, labels=True):
    xs = np.interp(wl, [wl[0], wl[-1]], [left, right])
    for x, wave in zip(xs[::5], wl[::5]):
        fig.line([(x, top), (x, bottom)])
        if labels:
            fig.text(x, bottom + 35, f"{wave:g}", 24, GRAY, "mm")
    return xs


def log_grid(fig, values, left, right, top, bottom, *, cutoff=None):
    """正数按 log10 映射。轴底另设一行，不把零伪装成某个正数。"""
    positive = values[values > 0]
    logs = np.log10(positive) if positive.size else np.array([-1., 0.])
    low, high = floor(logs.min()), ceil(logs.max())
    if cutoff is not None:
        low = max(low, cutoff)
    high = max(high, low + 1)
    span = bottom - 44 - top

    def y(log_value):
        return top + (high - log_value) * span / (high - low)

    # 保留首尾刻度；数量级很多时只选取部分整次幂。
    intervals = min(high - low, int(span // 36))
    for exponent in np.rint(np.linspace(low, high, intervals + 1)).astype(int):
        yy = y(exponent)
        fig.line([(left, yy), (right, yy)])
        # Noto Sans CJK 不包含所有上标数字。
        fig.text(left - 56, yy, "10", 24, GRAY, "rm")
        fig.text(left - 54, yy - 9, str(exponent).replace("-", "−"), 18, GRAY)
    fig.line([(left, bottom), (right, bottom)], "#A9BCC6", 2)
    label = "0" if cutoff is None else f"< 1e{cutoff}"
    fig.text(left - 20, bottom, label, 22, GRAY, "rm")

    def project(data):
        log_data = np.log10(data, out=np.full(np.shape(data), -np.inf), where=data > 0)
        return np.where(log_data < low, bottom, y(log_data))

    return project


def parameters(out, wl, inks, initial, solutions, gs):
    meta = f"{len(gs)} 次拟合     /     正式解 g = {gs[0]:.4g}     /     各次 g：{gs.min():.4g} – {gs.max():.4g}"
    fig = Figure(2140, "联合拟合  /  单层光学系数", meta)
    fig.box(64, 124, WIDTH - 64, 204, "#F2F6F8", 12)
    fig.line([(96, 164), (168, 164)], ORANGE, 4, True)
    fig.text(188, 164, "初值", 27)
    fig.line([(370, 164), (442, 164)], TEAL, 5)
    fig.dot(406, 164)
    fig.text(462, 164, "正式解", 27)
    if len(gs) > 1:
        fig.box(705, 150, 777, 178, BAND, 4)
        fig.text(797, 164, "各次解的最小值至最大值（非置信区间）", 27)
    else:
        fig.text(705, 164, "仅一次拟合，无跨次范围", 27, GRAY)
    fig.dot(1520, 164, True)
    fig.text(1540, 164, "正式解为零", 27)
    fig.text(2060, 164, "横轴：波长（nm）", 26, GRAY, "rm")

    for col, (title, sub) in enumerate([("吸收系数", "a"), ("散射系数", "s")]):
        left, right = 270 + col * 950, 1100 + col * 950
        center = (left + right) / 2
        fig.text(center - 20, 262, title, 34, anchor="mm", bold=True)
        fig.text(center + 65, 262, "σ", 37, TEAL, bold=True)
        fig.text(center + 90, 275, sub, 23, TEAL, bold=True)
        for row, ink in enumerate(inks):
            top = 323 + 326 * row
            bottom = top + 261
            if col == 0:
                name, color = INKS[ink]
                mid = (top + bottom) / 2
                fig.box(66, mid - 70, 152, mid + 16, color, 15, "#C6D5DD" if ink == "W" else None)
                fig.text(109, mid - 28, ink, 44, DARK if ink in "YW" else "white", "mm", True)
                fig.text(109, mid + 51, name, 26, GRAY, "mm")
                if row:
                    fig.line([(64, top - 33), (WIDTH - 64, top - 33)], "#EAF0F3", 2)
            xs = wavelengths(fig, wl, left, right, top, bottom, row == len(inks) - 1)
            start, fits = initial[:, row, col], solutions[:, :, row, col]
            project = log_grid(fig, np.vstack((start, fits)), left, right, top, bottom)
            if len(fits) > 1:
                upper = list(zip(xs, project(fits.max(axis=0))))
                lower = list(zip(xs, project(fits.min(axis=0))))
                fig.draw.polygon(points(upper + lower[::-1]), BAND)
            ys = project(fits[0])
            fig.line(zip(xs, ys), TEAL, 5)
            fig.line(zip(xs, project(start)), ORANGE, 3.5, True)
            for x, y, value in zip(xs, ys, fits[0]):
                fig.dot(x, y, value == 0)

    fig.text(68, 1984, "读图", 27, bold=True)
    guide = "各图纵轴独立，正值用对数刻度。底线是零值的显示地板，不代表最小正值。"
    if len(gs) > 1:
        guide += "色带触底表示至少一次拟合为零。"
    fig.text(205, 1984, guide, 26, GRAY)
    fig.note(2066, "不可辨识警告", "每波段的完整 Jacobian 有 12 列，最多可辨 9 个参数方向。即使多次拟合结果接近，也不能证明参数唯一。")
    fig.save(out / "parameters.png")


def identifiability(out, wl, sv, noise, rank):
    fig = Figure(1570, "逐波段可辨识性  /  奇异值与有效秩", "固定全局 g     /     σ 的移位对数坐标     /     不含正则项")
    fig.text(68, 160, "纯数据 Jacobian 的奇异值", 32, bold=True)
    fig.text(2090, 160, "按各波段内的大小排序，编号不代表固定的参数方向", 25, GRAY, "rm")
    for j, color in enumerate(SV_COLORS):
        x = 81 + j * 137
        fig.line([(x, 231), (x + 51, 231)], color, 4, j >= 9)
        fig.text(x + 63, 231, f"s{j + 1}", 25)
    fig.line([(1740, 231), (1815, 231)], ORANGE, 5, True)
    fig.text(1832, 231, "噪声参考阈值", 26, ORANGE, bold=True)

    left, right, top, bottom = 175, 2040, 300, 887
    xs = wavelengths(fig, wl, left, right, top, bottom, labels=False)
    # 仅在远低于全部阈值时折叠数值尾部，避免接近机器精度的值压扁主图。
    cutoff = None
    if noise.min() > 0:
        limit = floor(np.log10(noise.min())) - 2
        if np.any((sv > 0) & (sv < 10.0 ** limit)):
            cutoff = limit
    project = log_grid(fig, np.column_stack((sv, noise)), left, right, top, bottom, cutoff=cutoff)
    for j in reversed(range(sv.shape[1])):
        fig.line(zip(xs, project(sv[:, j])), SV_COLORS[j], 3.5, j >= 9)
    threshold = list(zip(xs, project(noise)))
    fig.line(threshold, "white", 9, True)
    fig.line(threshold, ORANGE, 5, True)
    floor_note = "轴底单列零值" if cutoff is None else f"零值及小于 1e{cutoff} 的奇异值合并显示在轴底"
    fig.text(175, 935, f"纵轴为对数刻度，{floor_note}。重合的奇异值曲线可能相互遮盖。", 24, GRAY)

    fig.line([(64, 986), (WIDTH - 64, 986)], GRID, 2)
    fig.text(68, 1044, "可辨方向数", 32, bold=True)
    fig.text(303, 1045, "严格高于噪声参考阈值的奇异值个数", 26, GRAY)
    fig.line([(1730, 1045), (1802, 1045)], AMBER, 3, True)
    fig.text(1820, 1045, "结构硬上限  9", 26, AMBER, bold=True)
    bottom = 1380
    xs = wavelengths(fig, wl, left, right, 1110, bottom)
    half = 0.34 * np.diff(xs).min()
    unit = 270 / max(9, rank.max())
    for tick in range(0, 13, 3):
        yy = bottom - tick * unit
        if yy >= 1110:
            fig.line([(left - half, yy), (right + half, yy)])
            fig.text(left - 49, yy, tick, 24, GRAY, "rm")
    for x, value in zip(xs, rank):
        y = bottom - value * unit
        if value:
            fig.box(x - half, y, x + half, bottom, TEAL, 3)
        inside = value >= 2
        fig.text(x, y + (23 if inside else -24), int(value), 24, "white" if inside else TEAL, "mm", True)
    fig.line([(left - half, bottom - 9 * unit), (right + half, bottom - 9 * unit)], AMBER, 3, True)
    fig.text(1107, 1464, "波长（nm）", 26, GRAY, "mm")
    fig.box(64, 1500, WIDTH - 64, 1557, TINT, 10)
    fig.text(92, 1528, "可辨方向是参数的线性组合，并不等于能单独确定的系数。结构上限由样品设计决定，正则项不能增加测量信息。", 25, TEAL)
    fig.save(out / "identifiability.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="含 diagnostics.npz 的目录，两个 PNG 也写入此处")
    out = parser.parse_args().out
    with np.load(out / "diagnostics.npz", allow_pickle=False) as data:
        wl = data["wl"]
        parameters(out, wl, data["inks"], data["initial"], data["solutions"], data["gs"])
        identifiability(out, wl, data["sv"], data["noise"], data["rank"])


if __name__ == "__main__":
    main()
