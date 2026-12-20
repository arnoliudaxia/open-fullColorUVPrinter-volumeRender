"""Stable62 print optics, adapted from VoxSlice_4_0 f37e108, previewer/stable62/{io,preview}.py."""

import json
from pathlib import Path
import warnings

import numpy as np


PACK_PATH = Path(__file__).with_name("pack.json")
DISPLAY_EXPOSURE = 1.85656
AIR = 6

# Each thread integrates one band of a column, retaining reflection from both
# sides. Transparent ink (5) and air (6) have identity transport.
CUDA = r'''
extern "C" __global__ void rays(const unsigned char *labels, const double *r,
                                const double *t, double *out, int depth, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * 10) return;
    int pixel = i / 10, band = i % 10;
    double front = 0, back = 0, trans = 1;
    for (int z = 0; z < depth; ++z) {
        int m = labels[(long long)z * count + pixel];
        if (m >= 5) continue;
        double rr = r[m*10+band], tt = t[m*10+band];
        double den = fmax(1 - back*rr, 1e-14);
        front += trans*trans*rr / den;
        back = rr + tt*tt*back / den;
        trans = trans*tt / den;
    }
    out[i] = front;
    out[count*10+i] = back;
    out[2*count*10+i] = trans;
}
'''


def km(k, s, step_mm):
    """Single-layer diffuse reflection and transmission, including zero K/S."""
    v = 2 * np.sqrt(k * (k + 2 * s)) * step_mm
    attenuation = np.exp(-v / 2)
    f = np.where(v < 1e-5, 1 - v / 2 + v*v / 6 - v*v*v / 24,
                 -np.expm1(-v) / np.maximum(v, 1e-20))
    den = (1 + attenuation * attenuation) / 2 + (k + s) * step_mm * f
    return s * step_mm * f / den, attenuation / den


def _cuda_backend(device):
    if device == "cpu":
        return None, None
    try:
        import cupy as cp

        kernel = cp.RawKernel(CUDA, "rays", options=("--fmad=false",))
        kernel.compile()
        return cp, kernel
    except Exception as exc:
        if device == "cuda":
            raise RuntimeError(f"CUDA unavailable; use uv run --extra vox4-cuda or --device cpu: {exc}") from exc
        if not isinstance(exc, ModuleNotFoundError) or exc.name != "cupy":
            warnings.warn(f"CUDA unavailable; using CPU: {exc}", stacklevel=2)
        return None, None


class Stable62:
    """The bundled calibration has a fixed C, M, Y, K, W, E material order."""

    def __init__(self, device="auto"):
        self.pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
        self.cp, self.kernel = _cuda_backend(device)
        self.device = "cuda" if self.cp is not None else "cpu"
        self.band_to_camera = np.asarray(self.pack["band_to_camera"])
        self.display = DISPLAY_EXPOSURE * np.asarray(self.pack["camera_to_linear_srgb"])

    def layer(self, step_mm):
        # Append air to the six calibrated inks. Keep the lookup tables on
        # the selected device across all batches for this axis.
        k, s = (np.vstack((self.pack[key], np.zeros(10))) for key in ("K", "S"))
        r, t = km(k, s, step_mm)
        if self.cp is not None:
            return self.cp.asarray(r), self.cp.asarray(t)
        return r, t

    def transport(self, rays, layer):
        """[depth, ray] labels -> [front/back/transmission, ray, band]."""
        r, t = layer
        depth, count = rays.shape
        if self.cp is not None:
            cp = self.cp
            out = cp.empty((3, count, 10), dtype=np.float64)
            self.kernel(((count * 10 + 127) // 128,), (128,), (
                cp.asarray(rays, order="C"), r, t, out, np.int32(depth), np.int32(count),
            ))
            return cp.asnumpy(out)

        front = np.zeros((count, 10))
        back = np.zeros_like(front)
        trans = np.ones_like(front)
        for labels in rays:
            rr, tt = r[labels], t[labels]
            den = np.maximum(1 - back * rr, 1e-14)
            front += trans * trans * rr / den
            back = rr + tt * tt * back / den
            trans = trans * tt / den
        return np.stack((front, back, trans))

    def finish(self, front, back, trans, backing):
        """Add the backing and surface return, then project onto camera channels."""
        field = front + trans * trans * backing / np.maximum(1 - back * backing, 1e-14)
        alpha = self.pack["internal_return"]
        escape = (1 - self.pack["normal_external_reflection"]) * (1 - alpha)
        return (escape * field / (1 - alpha * field)) @ self.band_to_camera

    def camera(self, optical):
        camera = self.pack["camera"]
        return optical * camera["gain_scalar"] + np.asarray(camera["black_residual"])

    def encode(self, linear_camera):
        rgb = np.maximum(linear_camera.astype(np.float64) @ self.display, 0)
        srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        return np.rint(np.clip(srgb, 0, 1) * 255).astype(np.uint8)
