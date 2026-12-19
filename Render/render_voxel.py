#!/usr/bin/env python3
"""Render forward spectra across visible CUDA devices and merge the bands."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.description = __doc__
    parser.add_argument(
        "--gpus", type=int, nargs="+", metavar="GPU",
        help="One to four distinct visible CUDA ordinals; defaults to all visible devices",
    )


def visible_device_count() -> int:
    """Query CUDA itself so visibility and enumeration match the workers."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise RuntimeError("Could not load the NVIDIA CUDA driver (libcuda.so.1)") from exc
    status = driver.cuInit(0)
    if status == 100:  # CUDA_ERROR_NO_DEVICE
        return 0
    if status != 0:
        raise RuntimeError(f"CUDA driver initialization failed (cuInit status {status})")
    count = ctypes.c_int()
    status = driver.cuDeviceGetCount(ctypes.byref(count))
    if status != 0:
        raise RuntimeError(f"Could not enumerate CUDA devices (cuDeviceGetCount status {status})")
    return count.value


def device_tokens(gpus: tuple[int, ...], visible: str | None) -> tuple[str, ...]:
    if not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        raise ValueError("GPU ordinals must be distinct and non-negative")
    if visible is None:
        return tuple(map(str, gpus))
    # CUDA stops enumerating at the first invalid/negative ordinal.
    tokens = []
    for token in visible.split(","):
        token = token.strip()
        if not token or token.startswith("-"):
            break
        tokens.append(token)
    if max(gpus) >= len(tokens):
        raise ValueError(f"--gpus exceeds the devices in CUDA_VISIBLE_DEVICES={visible!r}")
    selected = tuple(tokens[index] for index in gpus)
    if len(set(selected)) != len(selected):
        raise ValueError(f"--gpus selects duplicate devices in CUDA_VISIBLE_DEVICES={visible!r}")
    return selected


def select_devices(
    gpus: list[int] | None, visible: str | None, count: int, band_count: int,
) -> tuple[str, ...]:
    if count == 0:
        raise ValueError("No CUDA devices are visible; check the driver and CUDA_VISIBLE_DEVICES")
    if gpus is None:
        ordinals = tuple(range(min(count, band_count)))
    else:
        if len(gpus) > 4:
            raise ValueError("--gpus accepts at most four explicit GPU ordinals; omit it for automatic selection")
        ordinals = tuple(gpus)
        if ordinals and max(ordinals) >= count:
            raise ValueError(f"--gpus exceeds the {count} visible CUDA device(s)")
    return device_tokens(ordinals, visible)


def assign_bands(band_count: int, device_count: int) -> list[tuple[int, ...]]:
    return [tuple(range(i, band_count, device_count)) for i in range(device_count)]


def render_worker(
    args: argparse.Namespace, device: str, bands: tuple[int, ...], output: Path,
) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    # A spawned worker imports Mitsuba only after masking the device list.
    from Render import _voxel_renderer
    from Render.checkpoints import checkpoint_path

    def save_rgb(spp, rgb):
        np.save(checkpoint_path(output, spp), rgb, allow_pickle=False)

    print(f"CUDA device {device}: {len(bands)} wavelength bands", flush=True)
    radiance, run = _voxel_renderer.render_spectrum(args, bands, save_rgb=save_rgb)
    np.save(output, radiance, allow_pickle=False)
    for record in run["bands"]:
        record["cuda_visible_device"] = device
    return run


def merge_bands(parts: list[tuple[Path, dict]], band_count: int) -> tuple[np.ndarray, list[dict]]:
    radiance = None
    records = {}
    for path, run in parts:
        data = np.load(path, allow_pickle=False, mmap_mode="r")
        indices = [record["band_index"] for record in run["bands"]]
        if data.ndim != 4 or data.dtype != np.float32 or data.shape[-1] != len(indices):
            raise RuntimeError(f"Invalid worker radiance array: {path}")
        if radiance is None:
            radiance = np.empty((*data.shape[:-1], band_count), dtype=np.float32)
        elif data.shape[:-1] != radiance.shape[:-1]:
            raise RuntimeError("Workers produced mismatched view dimensions")
        for slot, record in enumerate(run["bands"]):
            index = record["band_index"]
            if not 0 <= index < band_count or index in records:
                raise RuntimeError(f"Invalid or repeated band index {index}")
            radiance[..., index] = data[..., slot]
            records[index] = record
    if radiance is None or len(records) != band_count:
        raise RuntimeError("Workers did not produce all wavelength bands")
    return radiance, [records[index] for index in range(band_count)]


def main() -> None:
    started = time.perf_counter()
    try:
        count = visible_device_count()
        if count == 0:
            raise ValueError("No CUDA devices are visible; check the driver and CUDA_VISIBLE_DEVICES")
        from Render import _voxel_renderer

        args = _voxel_renderer.parse_args(configure_parser)
        band_count = len(_voxel_renderer.D65_BAND_AVERAGES)
        devices = select_devices(args.gpus, os.environ.get("CUDA_VISIBLE_DEVICES"), count, band_count)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    if args.gpus is None and count > band_count:
        print(f"Using {band_count} of {count} visible CUDA devices (one per wavelength band)", flush=True)

    device_count = len(devices)
    assignments = assign_bands(band_count, device_count)
    with TemporaryDirectory(prefix="volume-render-bands-") as tmp:
        paths = [Path(tmp) / f"worker_{i}.npy" for i in range(device_count)]
        with ProcessPoolExecutor(
            max_workers=device_count, mp_context=mp.get_context("spawn"), max_tasks_per_child=1,
        ) as pool:
            jobs = [pool.submit(render_worker, args, device, bands, path)
                    for device, bands, path in zip(devices, assignments, paths, strict=True)]
            runs = [job.result() for job in jobs]
        radiance, records = merge_bands(list(zip(paths, runs, strict=True)), band_count)

        run = {**runs[0], "bands": records}
        if args.spp_checkpoints:
            run["checkpoint_workers"] = paths
        _voxel_renderer.write_render_results(args, radiance, run, started, extra_metadata={
            "execution": {1: "single_gpu", 2: "dual_gpu_wavelength_split"}.get(
                device_count, "multi_gpu_wavelength_split",
            ),
            "gpu_count": device_count,
            "cuda_devices": list(devices),
            "gpu_band_assignments": [
                {"cuda_visible_device": device, "band_indices": list(bands)}
                for device, bands in zip(devices, assignments, strict=True)
            ],
        })


if __name__ == "__main__":
    main()
