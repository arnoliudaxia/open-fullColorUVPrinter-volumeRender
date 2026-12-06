from collections.abc import Sequence

import colour
import numpy as np


def spectral_reflectance_to_xyz(
    wavelengths_nm: Sequence[float],
    reflectances: Sequence[float],
) -> tuple[float, float, float]:
    """Convert a reflectance spectrum to normalized CIE XYZ under D65."""
    wavelengths = np.asarray(wavelengths_nm, dtype=float)
    values = np.asarray(reflectances, dtype=float)

    if wavelengths.ndim != 1 or values.ndim != 1:
        raise ValueError("wavelengths_nm and reflectances must be one-dimensional")
    if wavelengths.size != values.size:
        raise ValueError("wavelengths_nm and reflectances must have the same length")
    if wavelengths.size < 2:
        raise ValueError("at least two spectral samples are required")
    if not np.all(np.isfinite(wavelengths)) or not np.all(np.isfinite(values)):
        raise ValueError("spectral data must contain only finite values")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("reflectances must be in the range [0, 1]")

    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    values = values[order]
    if np.any(np.diff(wavelengths) <= 0.0):
        raise ValueError("wavelengths_nm must not contain duplicate values")

    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    illuminant = colour.SDS_ILLUMINANTS["D65"]
    x_bar = np.interp(wavelengths, cmfs.wavelengths, cmfs.values[:, 0])
    y_bar = np.interp(wavelengths, cmfs.wavelengths, cmfs.values[:, 1])
    z_bar = np.interp(wavelengths, cmfs.wavelengths, cmfs.values[:, 2])
    d65 = np.interp(wavelengths, illuminant.wavelengths, illuminant.values)

    normalization = np.trapezoid(d65 * y_bar, wavelengths)
    if normalization <= 0.0:
        raise ValueError("wavelength range does not overlap the visible D65 observer data")

    x = np.trapezoid(values * d65 * x_bar, wavelengths) / normalization
    y = np.trapezoid(values * d65 * y_bar, wavelengths) / normalization
    z = np.trapezoid(values * d65 * z_bar, wavelengths) / normalization
    return float(x), float(y), float(z)


def spectral_radiance_to_xyz(
    wavelengths_nm: Sequence[float],
    radiances: np.ndarray | Sequence[float],
    reference_white: Sequence[float],
) -> np.ndarray:
    """Convert spectral radiance samples to normalized CIE XYZ.

    ``radiances`` may be a single spectrum of shape ``(W,)`` or an image of
    shape ``(..., W)``. ``reference_white`` must be expressed in the same
    radiometric units and sampling as the radiance. Dividing by its CIE Y
    integral makes that spectrum the unit-luminance display white.
    """
    wavelengths = np.asarray(wavelengths_nm, dtype=float)
    values = np.asarray(radiances, dtype=float)
    white = np.asarray(reference_white, dtype=float)

    if wavelengths.ndim != 1 or white.ndim != 1:
        raise ValueError("wavelengths_nm and reference_white must be one-dimensional")
    if wavelengths.size < 2:
        raise ValueError("at least two spectral samples are required")
    if values.ndim < 1 or values.shape[-1] != wavelengths.size:
        raise ValueError("the last radiance dimension must match wavelengths_nm")
    if white.size != wavelengths.size:
        raise ValueError("reference_white and wavelengths_nm must have the same length")
    if not np.all(np.isfinite(wavelengths)) or not np.all(np.isfinite(values)):
        raise ValueError("spectral data must contain only finite values")
    if not np.all(np.isfinite(white)):
        raise ValueError("reference_white must contain only finite values")
    if np.any(values < 0.0) or np.any(white < 0.0):
        raise ValueError("radiance and reference_white must be non-negative")

    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    values = values[..., order]
    white = white[order]
    if np.any(np.diff(wavelengths) <= 0.0):
        raise ValueError("wavelengths_nm must not contain duplicate values")

    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    xyz_bar = np.column_stack(
        [
            np.interp(wavelengths, cmfs.wavelengths, cmfs.values[:, channel])
            for channel in range(3)
        ]
    )
    normalization = np.trapezoid(white * xyz_bar[:, 1], wavelengths)
    if normalization <= 0.0:
        raise ValueError("reference_white has no positive CIE Y response")

    xyz = np.trapezoid(
        values[..., :, np.newaxis] * xyz_bar,
        wavelengths,
        axis=-2,
    ) / normalization
    return np.asarray(xyz, dtype=float)


def xyz_array_to_srgb(
    xyz: np.ndarray | Sequence[float],
    *,
    apply_encoding: bool = True,
    clip: bool = True,
) -> np.ndarray:
    """Convert one or more normalized XYZ values to linear or encoded sRGB."""
    xyz_values = np.asarray(xyz, dtype=float)
    if xyz_values.ndim < 1 or xyz_values.shape[-1] != 3:
        raise ValueError("the last xyz dimension must contain X, Y, Z")
    if not np.all(np.isfinite(xyz_values)):
        raise ValueError("xyz must contain only finite values")

    rgb = colour.XYZ_to_sRGB(
        xyz_values,
        apply_cctf_encoding=apply_encoding,
    )
    if clip:
        rgb = np.clip(rgb, 0.0, 1.0)
    return np.asarray(rgb, dtype=float)


def xyz_to_lab(xyz: Sequence[float]) -> tuple[float, float, float]:
    """Convert normalized CIE XYZ to CIELAB using the D65 white point."""
    xyz_values = np.asarray(xyz, dtype=float)
    if xyz_values.shape != (3,):
        raise ValueError("xyz must contain exactly three values: X, Y, Z")
    if not np.all(np.isfinite(xyz_values)):
        raise ValueError("xyz must contain only finite values")

    d65_xy = colour.CCS_ILLUMINANTS[
        "CIE 1931 2 Degree Standard Observer"
    ]["D65"]
    lab = colour.XYZ_to_Lab(xyz_values, illuminant=d65_xy)
    return tuple(float(value) for value in lab)


def xyz_to_srgb(xyz: Sequence[float], clip: bool = True) -> tuple[float, float, float]:
    """Convert normalized CIE XYZ to display-encoded sRGB under D65."""
    xyz_values = np.asarray(xyz, dtype=float)
    if xyz_values.shape != (3,):
        raise ValueError("xyz must contain exactly three values: X, Y, Z")
    if not np.all(np.isfinite(xyz_values)):
        raise ValueError("xyz must contain only finite values")

    rgb = xyz_array_to_srgb(xyz_values, clip=clip)
    return tuple(float(value) for value in rgb)


def delta_e_2000(
    lab1: Sequence[float],
    lab2: Sequence[float],
    k_l: float = 1.0,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> float:
    """Calculate CIEDE2000 color difference between two CIELAB colors."""
    lab1_values = np.asarray(lab1, dtype=float)
    lab2_values = np.asarray(lab2, dtype=float)
    if lab1_values.shape != (3,) or lab2_values.shape != (3,):
        raise ValueError("lab1 and lab2 must each contain exactly three values: L*, a*, b*")
    if not np.all(np.isfinite(lab1_values)) or not np.all(np.isfinite(lab2_values)):
        raise ValueError("lab1 and lab2 must contain only finite values")

    weights = (float(k_l), float(k_c), float(k_h))
    if weights == (1.0, 1.0, 1.0):
        textiles = False
    elif weights == (2.0, 1.0, 1.0):
        textiles = True
    else:
        raise ValueError(
            "colour-science supports CIEDE2000 weights (1, 1, 1) or "
            "textiles weights (2, 1, 1)"
        )

    difference = colour.delta_E(
        lab1_values,
        lab2_values,
        method="CIE 2000",
        textiles=textiles,
    )
    return float(difference)


def main() -> None:
    rng = np.random.default_rng(seed=42)
    wavelengths_nm = np.arange(360.0, 831.0, 5.0)

    spectrum1 = rng.uniform(0.1, 0.9, size=wavelengths_nm.size)
    spectrum2 = np.clip(
        spectrum1 + rng.normal(0.0, 0.03, size=wavelengths_nm.size),
        0.0,
        1.0,
    )

    xyz1 = spectral_reflectance_to_xyz(wavelengths_nm, spectrum1)
    xyz2 = spectral_reflectance_to_xyz(wavelengths_nm, spectrum2)
    lab1 = xyz_to_lab(xyz1)
    lab2 = xyz_to_lab(xyz2)
    difference = delta_e_2000(lab1, lab2)

    print(f"Spectrum 1 XYZ: {xyz1}")
    print(f"Spectrum 2 XYZ: {xyz2}")
    print(f"Spectrum 1 Lab: {lab1}")
    print(f"Spectrum 2 Lab: {lab2}")
    print(f"Delta E 2000: {difference:.6f}")


if __name__ == "__main__":
    main()
