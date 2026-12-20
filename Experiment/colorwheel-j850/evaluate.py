"""Score the full J850 replay against the two photos using fixed disk registration."""

import argparse
import csv
import json
from pathlib import Path
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message='"(Matplotlib|SciPy)" related API features')
    from colour.difference import delta_E_CIE2000 as de00

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = 180
Y, X = np.mgrid[-R:R+1, -R:R+1] / R
XYZ = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .072175], [.0193339, .119192, .9503041]])
PATCHES = dict(center=-1, cyan_blue=30, dark_green=90, yellow=150, red=210, magenta=270, dark_blue=330)
SRGB = np.arange(256) / 255
LINEAR = np.where(SRGB <= .04045, SRGB / 12.92, ((SRGB + .055) / 1.055) ** 2.4)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def encode(rgb):
    v = np.clip(rgb, 0, 1)
    return np.rint(255 * np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055)).astype("uint8")


def lab(rgb):
    z = (rgb @ XYZ.T) / XYZ.sum(axis=1)
    d = 6 / 29
    a, b, c = np.moveaxis(np.where(z > d**3, np.cbrt(z), z / (3 * d**2) + 4 / 29), -1, 0)
    return np.stack([116 * b - 16, 500 * (a - b), 200 * (b - c)], axis=-1)


def rotate(x, y, angle):
    c, s = np.cos(angle), np.sin(angle)
    return c * x - s * y, s * x + c * y


def sample(rgb, x, y, dtype=np.float32):
    """Bilinear interpolation in linear light, with replicated edges."""
    h, w = rgb.shape[:2]
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    i, j = np.minimum(x.astype(int), w - 2), np.minimum(y.astype(int), h - 2)
    dx, dy = (x - i)[..., None], (y - j)[..., None]
    lut = LINEAR.astype(dtype)
    # Preserve the original y-then-x weighting order at float32 rounding ties.
    return (lut[rgb[j, i]] * (1 - dy) * (1 - dx) + lut[rgb[j, i + 1]] * (1 - dy) * dx
            + lut[rgb[j + 1, i]] * dy * (1 - dx) + lut[rgb[j + 1, i + 1]] * dy * dx).astype(dtype)


def smooth(image, sigma):
    # Separable Gaussian, truncated at 4 sigma; keep input precision between passes.
    r = int(4 * sigma + .5)
    kernel = np.exp(-.5 / sigma**2 * np.arange(-r, r + 1)**2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        pad = [(0, 0)] * 3
        pad[axis] = (r, r)
        padded = np.pad(image.astype(float), pad, mode="edge")
        image = (sliding_window_view(padded, len(kernel), axis=axis) @ kernel).astype(image.dtype)
    return image


def photo(path, ellipse, k=0, roll=0):
    cx, cy, a, b, tilt = ellipse
    u, v = rotate(X, Y, np.deg2rad(roll))
    dx, dy = rotate(a * u * np.sqrt(1 - k**2) / (1 - k * v), b * (v - k) / (1 - k * v), tilt)
    return sample(read(path), cx + dx, cy + dy)


def perspective(folder, x, y):
    rgb = read(folder / "rgb.png")
    meta = load(folder / "metadata.json")
    size = 320 if folder.parent.name == "depth" else 1024
    if rgb.shape[:2] != (size, size):
        raise ValueError(f"{folder}: expected a {size} x {size} render")
    return sample(rgb, *project(meta, x, y, size))


def project(meta, x, y, size, z_mm=2.506):
    # World units in mm; both square resolutions use pixel centers at integer coordinates.
    pos = np.array(meta["position_largest_extent"]) * 50.038
    fwd = np.array(meta["target_largest_extent"]) * 50.038 - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, meta["up"])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    p = np.stack([25 * x, -25 * y, np.full_like(x, z_mm)], axis=-1) - pos
    half = size / 2
    f = half / np.tan(np.deg2rad(meta["fov_degrees"] / 2))
    return half - .5 + f * (p @ right) / (p @ fwd), half - .5 - f * (p @ up) / (p @ fwd)


def scenes():
    lights = ("environment", "area")
    for prefix, view in (("topdown_", "top"), ("", "side"), ("photo_check/matched_", "side")):
        for light in lights:
            yield prefix + light, view
    for prefix in ("dielectric_test/ior100", "dielectric_test/ior150", "dielectric_test/depth96/ior100",
                   "dielectric_test/depth96/ior150", "voxel_face_test"):
        for light in lights:
            yield f"{prefix}/topdown_{light}", "top"
            yield f"{prefix}/matched_{light}", "side"
    for ior in (100, 150):
        for depth in (12, 48, 96, 192, 384):
            yield f"dielectric_test/depth/ior{ior}_d{depth}", "top"


def renders(root, x, y):
    for folder, ref in scenes():
        yield f"{folder}/rgb.png", ref, "", perspective(root / folder, x, y)

    result = load(root / "vox4/result.json")
    view = result["views"]["1"]
    if not result["reverse_z"] or view["rotation_quarter_turns"] != 0:
        raise ValueError("Expected reverse-Z, unrotated Vox4 view 1")
    matrix = np.array(load(ROOT / "Render/vox4/pack.json")["camera_to_linear_srgb"])
    mm_y, mm_x = view["extent_mm"]
    for bg in ("black", "white"):
        for kind in ("camera", "optical"):
            item = view["backgrounds"][bg][kind]
            h, w, _ = item["shape"]
            u, v = (w - 1) / 2 - x * 25 * w / mm_x, (h - 1) / 2 - y * 25 * h / mm_y
            path = "vox4/" + item["image"]
            yield path, "top", result["display_exposure"], sample(read(root / path), u, v)
            if kind == "camera":
                # Reproduce the 1x 8-bit display in memory, not a gain applied to a clipped PNG.
                path = "vox4/" + item["linear"]
                native = np.fromfile(root / path, dtype="<f4").reshape(item["shape"])
                yield path, "top", 1.0, sample(encode(native @ matrix), u, v, float)


def score(ref, test, mask):
    a, b = ref[mask], test[mask]
    gain = float((a @ XYZ[1]).mean() / (b @ XYZ[1]).mean())
    adjusted = np.clip(test * gain, 0, 1)
    a, b = lab(a), lab(b)
    raw, matched = de00(a, b), de00(a, lab(adjusted[mask]))
    dc = np.linalg.norm(b[:, 1:], axis=1) - np.linalg.norm(a[:, 1:], axis=1)
    return (raw.mean(), np.percentile(raw, 90), matched.mean(), np.percentile(matched, 90),
            gain, (b[:, 0] - a[:, 0]).mean(), dc.mean()), adjusted


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns.split())
        for row in rows:
            writer.writerow(f"{v:.8f}" if isinstance(v, float) else v for v in row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", type=Path, default=ROOT / "outputs/colorwheel-j850-replay")
    parser.add_argument("--photos", type=Path, default=ROOT / "Data/色轮")
    parser.add_argument("--output-dir", type=Path, help="default: <renders>/scores")
    args = parser.parse_args()
    out = args.output_dir or args.renders / "scores"
    config = load(HERE / "config/registration.json")
    reg = config["registration"]
    top, side = config["photo_ellipses"]
    sigma = R * config["sigma_radius"]
    mask = np.hypot(X, Y) <= config["roi_radius"]
    refs = {"top": smooth(photo(args.photos / "image copy.png", top), sigma),
            "side": smooth(photo(args.photos / "image.png", side, reg["k"], reg["side_roll_deg"]), sigma)}
    x, y = rotate(X, Y, -np.deg2rad(reg["clockwise_rotation_deg"]))
    regions = {}
    for name, theta in PATCHES.items():
        center = 0 if theta == -1 else .77 * np.exp(1j * np.deg2rad(theta))
        regions[name] = np.nonzero(abs(X + 1j * Y - center) < .075)
    scores, patches = [], []
    for path, view, display, image in renders(args.renders, x, y):
        ref, test = refs[view], smooth(image, sigma)
        stats, adjusted = score(ref, test, mask)
        scores.append((path, view, display, *stats))
        for name, region in regions.items():
            # Compare mean linear colors, not the mean of per-pixel errors.
            means = np.array([im[region].mean(axis=0) for im in (ref, test, adjusted)])
            a, b, c = lab(means)
            patches.append((path, name, PATCHES[name], *encode(means[:2]).ravel(), de00(a, b), de00(a, c), b[0] - a[0]))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "scores.csv", "path photo vox4_display de00_mean de00_p90 matched_de00_mean "
              "matched_de00_p90 gain dL_mean dC_mean", scores)
    write_csv(out / "patches.csv", "path patch theta_deg ref_r ref_g ref_b r g b de00 matched_de00 dL", patches)
    print(f"{len(scores)} images, {len(patches)} patches -> {out}")


if __name__ == "__main__":
    main()
