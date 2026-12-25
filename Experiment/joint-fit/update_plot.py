"""V2 chat figure. Use the report's validated rows and pooled metrics directly."""

from math import ceil, floor, log10

from PIL import Image, ImageDraw


INK, MUTED, LINE = "#123347", "#506778", "#D9E4E8"
ORANGE, TEAL, VIOLET = "#BF561C", "#008574", "#8253BE"
COLORS = (ORANGE, TEAL, VIOLET)


def scale(values):
    """Padded, readable tick marks even for nearly flat black spectra (in %)."""
    lo, hi = min(values), max(values)
    span = max(hi - lo, 0.2)
    unit = 10 ** floor(log10(span / 3))
    step = next(x * unit for x in (1, 2, 2.5, 5, 10) if x * unit >= span / 3)
    return [step * i for i in range(floor((lo - span * .06) / step), ceil((hi + span * .06) / step) + 1)]


def update_plot(path, report, font):
    width, height = 2040, 1240
    image = Image.new("RGB", (width * 2, height * 2), "#F2F7F8")
    d = ImageDraw.Draw(image)

    def text(x, y, s, size=25, color=INK, bold=False, anchor="lm"):
        d.text((2*x, 2*y), s, font=font(2*size, bold), fill=color, anchor=anchor)

    def stroke(points, color, weight=3, dashed=False):
        pts = [(x*2, y*2) for x, y in points]
        if dashed:
            for (x, y), (u, v) in zip(pts, pts[1:]):
                # Centre gaps between samples, preserving both endpoints.
                d.line((x, y, x+.3*(u-x), y+.3*(v-y)), color, weight*2)
                d.line((u, v, u+.3*(x-u), v+.3*(y-v)), color, weight*2)
        else:
            d.line(pts, color, weight*2, joint="curve")

    def marker(x, y):
        d.ellipse((2*x-7, 2*y-7, 2*x+7, 2*y+7), INK, "white", 2)

    def card(x, y, w, row, key):
        d.rounded_rectangle((2*x, 2*y, 2*(x+w), 2*(y+394)), 32, "white", LINE, 2)
        text(x+20, y+34, f"{key}  {row['layers']} 层", 28, bold=True)
        text(x+163, y+34, f"{row['layers'] * report['layer_um']:g} µm", 21, MUTED)
        text(x+w-20, y+34, "反射率 %", 21, MUTED, anchor="rm")
        left, right, top, bottom = x+66, x+w-33, y+78, y+283
        series = {m: [100*v for v in row[m]] for m in ("measured", "before", "after", "cv")}
        ticks = scale([v for a in series.values() for v in a])

        def py(v):
            return bottom - (bottom-top)*(v-ticks[0])/(ticks[-1]-ticks[0])

        xs = [left+(right-left)*(wl-400)/300 for wl in report["wl"]]
        for v in ticks:
            stroke([(left, py(v)), (right, py(v))], LINE, 1)
            text(left-9, py(v), f"{v:g}", 19, MUTED, anchor="rm")
        for xx, wl in zip(xs[::10], report["wl"][::10]):
            stroke([(xx, top), (xx, bottom)], "#EAF0F2", 1)
            text(xx, bottom+22, str(wl), 20, MUTED, anchor="mm")
        for method, col, weight in (("measured", INK, 2), ("before", ORANGE, 3), ("after", TEAL, 4), ("cv", VIOLET, 3)):
            stroke([(xx, py(v)) for xx, v in zip(xs, series[method])], col, weight, method in ("before", "cv"))
        for xx, v in zip(xs, series["measured"]):
            marker(xx, py(v))
        text(x+17, y+354, "RMSE", 22, MUTED, True)
        for i, (v, col) in enumerate(zip(row["rmse"], COLORS)):
            text(x+96+(i+.5)*(w-100)/3, y+353, f"{100*v:.2f}", 25, col, True, "mm")

    rows = report["rows"]
    groups = [g for g in report["groups"] if "cv" in g]
    text(44, 55, f"新增 {sum(g['count'] for g in groups)} 个样品  /  逐厚度光谱", 45, bold=True)
    for x, title, col in ((855, "实测", INK), (1080, "V1 / 无损对照", ORANGE), (1480, "V2 回查", TEAL), (1775, "逐档留一", VIOLET)):
        stroke([(x+i*13, 57) for i in range(5)], col, 4, col in (ORANGE, VIOLET))
        if col == INK:
            for i in range(5):
                marker(x+i*13, 57)
        text(x+68, 55, title, 28, col, True)
    for j, group in enumerate(groups):
        y = 145 + 496*j
        key = rows[group["ids"][0]]["cohort"]
        baseline = "V1" if key == "K" else "无损对照"
        text(44, y, f"{key}   {group['name']}   /   {group['count']} 档", 33, bold=True)
        text(435, y, "组 RMSE (pp)  /  平均 ΔE00", 25, MUTED)
        for i, (label, col) in enumerate(zip((baseline, "V2", "留一"), COLORS)):
            text((850, 1300, 1670)[i], y, f"{label}   {100*group['rmse'][i]:.2f}  /  {group['de'][i]:.2f}", 28, col, True)
        pitch = (width-68)/group["count"]
        for i, idx in enumerate(group["ids"]):
            card(42 + pitch*i, y+43, pitch-16, rows[idx], key)
    text(44, 1137, f"K 基线为 V1 已发布参数的正视模拟（g = {report['g_before']:.6f}）；E 为理想透明对照（σa = σs = 0），不是 V1 预测。留一：每次剔除该厚度样品后重拟合。", 25, INK)
    text(44, 1190, "横轴：波长 (nm)，纵轴按各图单独缩放。RMSE 单位为百分点 (pp)，按样品和波段池化；色差按 D65 / 2° 计算。V2 回查包含该样品，留一不含。", 24, MUTED)
    image.resize((width, height), Image.Resampling.LANCZOS).save(path)
