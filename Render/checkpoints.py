"""Progressive SPP accumulation, independent of the integrator and GPU count."""

from argparse import Namespace
from pathlib import Path

import numpy as np


def intermediate_spp(values: list[int] | None, total: int) -> list[int] | None:
    """The final SPP already has a full-resolution EXR in the normal output."""
    if not values:
        return None
    if any(n < 1 or n > total for n in values):
        raise ValueError("--spp-checkpoints values must be between 1 and --spp")
    return sorted(set(values) - {total}) or None


def sample_batches(args: Namespace) -> list[dict[str, int]]:
    batches = []
    previous = 0
    for i, target in enumerate([*args.spp_checkpoints, args.spp]):
        batches.append({
            "cumulative_spp": target,
            "spp": target - previous,
            "seed": (args.seed + i) & 0xffffffff,
        })
        previous = target
    return batches


def render_progressive(args, render_batch, rgb_weights, save_rgb):
    """Keep one running spectrum; only export linear RGB for earlier targets."""
    mean = None
    for batch in sample_batches(args):
        target = batch["cumulative_spp"]
        part = Namespace(**vars(args))
        part.spp, part.seed = batch["spp"], batch["seed"]
        print(f"SPP {target}/{args.spp}: +{part.spp}, seed={part.seed}", flush=True)
        image, records = render_batch(part)
        if mean is None:
            mean, totals = image, records
        else:
            # Each integrator returns a mean for its own batch, not a sum.
            image -= mean
            image *= part.spp / target
            mean += image
            for total, record in zip(totals, records, strict=True):
                total["render_seconds"] += record["render_seconds"]
        del image
        if target < args.spp:
            # The matrix includes full-spectrum reference-white normalization.
            # Partial GPU contributions may be negative; never clip or encode.
            save_rgb(target, (mean @ rgb_weights).astype(np.float32))
    return mean, totals


def checkpoint_path(worker_file: Path, spp: int) -> Path:
    return worker_file.with_suffix(f".{spp}.rgb.npy")


def merge_checkpoint(worker_files, spp, view_index, shape, gain):
    """Read only one view of one checkpoint at a time, summing disjoint bands."""
    rgb = np.zeros(shape, dtype=np.float64)
    for worker in worker_files:
        data = np.load(checkpoint_path(worker, spp), mmap_mode="r", allow_pickle=False)
        if data.ndim != 4 or data.shape[1:] != shape or data.dtype != np.float32:
            raise RuntimeError(f"Invalid {spp} spp RGB contribution from {worker}")
        rgb += data[view_index]
    rgb *= gain
    if not np.isfinite(rgb).all():
        raise RuntimeError(f"Non-finite linear RGB at {spp} spp")
    return rgb.astype(np.float32)
