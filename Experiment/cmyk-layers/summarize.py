"""Reduce the linear spectral renders before sRGB encoding, clipping or quantization."""

import csv
import json
from pathlib import Path
import warnings

import numpy as np
from PIL import Image

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message='.*"Matplotlib" related API features are not available.*')
    import colour

from utility.color import delta_e_2000, spectral_reflectance_to_xyz, xyz_array_to_srgb, xyz_to_lab


def read_spectrum(path, wavelengths, *, center=False):
    with np.load(path / "mono31_single_seed.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["wavelengths_nm"], wavelengths)
        # Keep Render's own D65 band averages for display. Divide them out for
        # the wavelength-by-wavelength comparison against adding-doubling.
        xyz, radiance = data["xyz"], data["radiance"]
        if center:
            h, w = xyz.shape[:2]
            roi = np.s_[h // 4:h - h // 4, w // 4:w - w // 4]
            xyz, radiance = xyz[roi], radiance[roi]
        return (xyz.mean((0, 1), dtype=float),
                radiance.mean((0, 1), dtype=float) / data["reference_white"])


def rgb8(xyz):
    return np.rint(255 * xyz_array_to_srgb(xyz)).astype(int)


def lab10(reflectance):
    """Reproduce the DS-210 Lab using a D65/10° sum on the 31-band grid."""
    observer = "CIE 1964 10 Degree Standard Observer"
    wl = np.arange(400, 701, 10)
    d65 = colour.SDS_ILLUMINANTS["D65"][wl]
    weights = colour.MSDS_CMFS[observer][wl] * d65[:, None]
    xyz = reflectance @ weights / weights[:, 1].sum()
    return colour.XYZ_to_Lab(xyz, illuminant=colour.CCS_ILLUMINANTS[observer]["D65"])


def display_lab(rgb):
    """Lab of the final 8-bit sRGB swatch, including gamut clipping and quantization."""
    return xyz_to_lab(colour.sRGB_to_XYZ(np.asarray(rgb) / 255))


def collect(folder, ink, layers, white_layers):
    ad = json.loads((folder / "ad.json").read_text())
    if ad["thickness_layers"] != layers or ad["white_layers"] != white_layers:
        raise ValueError(f"Inconsistent layer counts: {folder}")
    for name in ("render", "hemi"):
        run = json.loads((folder / name / "run_metadata.json").read_text())
        geometry = run["geometry"]
        if run["g"] != ad["g"] or geometry["volume_boundary_ior"] != ad["n"]:
            raise ValueError(f"Inconsistent g or n: {folder / name}")
        np.testing.assert_allclose(geometry["extent_mm_xyz"], [50, 50, (white_layers + layers) * 0.014])
        if any(light["effective_scale"] != 1 or light["environment_scale"] != 0
               for light in run["lighting_per_view"]):
            raise ValueError(f"Expected unit radiance from above only: {folder / name}")

    table = np.genfromtxt(folder / "ad.csv", delimiter=",", names=True)
    wl, uru, ur1 = table["wavelength_nm"], table["uru"], table["ur1"]
    normal_xyz, normal = read_spectrum(folder / "render", wl, center=True)
    views = json.loads((folder / "quadrature.json").read_text())
    weights = [v["weight"] for v in views]
    np.testing.assert_allclose(sum(weights), 1.0)
    samples = [read_spectrum(folder / "hemi" / v["view"], wl) for v in views]
    hemi_xyz, hemi = (np.average(values, axis=0, weights=weights) for values in zip(*samples))

    # Vox4's .f32 is in camera space, not sRGB. Uniform XY gives identical
    # columns; read the calibrated display value directly from the PNG.
    with Image.open(folder / "vox4/v1_black_camera.png") as image:
        vox4 = image.getpixel((image.width // 2, image.height // 2))
    colors = {"uru": ad["rgb8"], "ur1": rgb8(spectral_reflectance_to_xyz(wl, ur1)),
              "render": rgb8(normal_xyz), "hemi": rgb8(hemi_xyz), "vox4": vox4}
    row = {"ink": ink, "layers": layers, "top_mm": round(ad["thickness_mm"], 3), "white_layers": white_layers}
    lab = {}
    for method, rgb in colors.items():
        row[f"{method}_hex"] = "#%02X%02X%02X" % tuple(rgb)
        lab[method] = display_lab(rgb)
    for a, b in [("uru", "render"), ("uru", "vox4"), ("render", "vox4"), ("ur1", "render"), ("uru", "hemi")]:
        row[f"de00_{a}_{b}"] = round(delta_e_2000(lab[a], lab[b]), 5)
    # Isolate transport differences: use identical D65 samples and no display
    # gamut mapping/rounding. Vox4 has no comparable 31-band spectrum.
    for label, ref, test in [("ur1_render", ur1, normal), ("uru_hemi", uru, hemi)]:
        a, b = (xyz_to_lab(spectral_reflectance_to_xyz(wl, r)) for r in (ref, test))
        row[f"spectral_de00_{label}"] = round(delta_e_2000(a, b), 5)
        row[f"spectral_rmse_{label}"] = round(float(np.sqrt(np.mean((ref - test)**2))), 7)
    spectra = [(ink, layers, int(w), *values) for w, *values in zip(wl, uru, hemi, ur1, normal, strict=True)]
    return row, spectra


def summarize(output: Path, cases):
    white_layers = int(json.loads((cases[0][0] / "ad.json").read_text())["white_layers"])
    rows, spectra = [], []
    for folder, ink, layers in cases:
        row, bands = collect(folder, ink, layers, white_layers)
        rows.append(row)
        spectra.extend(bands)
    with (output / "colors.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output / "spectra.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["ink", "layers", "wavelength_nm", "uru", "render_hemi", "ur1", "render_normal"])
        writer.writerows(spectra)
    return white_layers
