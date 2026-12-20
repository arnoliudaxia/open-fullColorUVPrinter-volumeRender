"""Decode the project's X-packed 4-bit NPZ into VoxSlice labels."""

import json
from pathlib import Path

import numpy as np


_LABELS = {
    "c": 0, "cyan": 0, "blue": 0,
    "m": 1, "magenta": 1, "red": 1,
    "y": 2, "yellow": 2,
    "k": 3, "black": 3,
    "w": 4, "white": 4,
    "e": 5, "transparent": 5, "clear": 5,
    "a": 6, "air": 6,
}


def _material_names(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("bits_per_index") != 4:
        raise ValueError(f"{path} must declare bits_per_index=4")
    mapping = data.get("material_to_index")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{path} needs a non-empty material_to_index mapping")
    if (len(mapping) > 16 or any(type(i) is not int for i in mapping.values())
            or sorted(mapping.values()) != list(range(len(mapping)))):
        raise ValueError("material indices must be unique 4-bit integers contiguous from zero")
    return sorted(mapping, key=mapping.__getitem__)


def load_volume(voxel_npz: Path, material_map: Path) -> np.ndarray:
    """Return C-contiguous uint8 labels in the original (Z, Y, X) order."""
    names = _material_names(material_map)
    with np.load(voxel_npz, allow_pickle=False) as archive:
        missing = {"shape_zyx", "bits_per_index", "material_indices_packed"} - set(archive.files)
        if missing:
            raise ValueError(f"{voxel_npz} is missing arrays {sorted(missing)}")
        bits = archive["bits_per_index"]
        if bits.shape != () or bits.dtype.kind not in "iu" or bits.item() != 4:
            raise ValueError(f"{voxel_npz} must declare scalar bits_per_index=4")
        shape = archive["shape_zyx"]
        if shape.shape != (3,) or shape.dtype.kind not in "iu" or shape.min() <= 0:
            raise ValueError("shape_zyx must contain three positive integers")
        nz, ny, nx = map(int, shape)
        packed = archive["material_indices_packed"]

    expected = (nz, ny, (nx + 1) // 2)
    if packed.dtype != np.uint8 or packed.shape != expected:
        raise ValueError(f"expected packed uint8 {expected}, got {packed.dtype} {packed.shape}")
    if nx % 2 and packed[:, :, -1].max() > 0x0F:
        raise ValueError("odd-width packed volume has non-zero padding")

    # Keep invalid indices as 16 + index so only actual voxels trigger errors.
    labels = np.arange(16, 32, dtype=np.uint8)
    for index, name in enumerate(names):
        labels[index] = _LABELS.get(name.strip().lower(), 16 + index)
    values = np.arange(256, dtype=np.uint8)
    even, odd = labels[values & 0x0F], labels[values >> 4]

    volume = np.empty((nz, ny, nx), dtype=np.uint8)
    for src, dst in zip(packed, volume):
        dst[:, 0::2] = even[src]
        dst[:, 1::2] = odd[src[:, :nx // 2]]
        index = int(dst.max()) - 16
        if index >= len(names):
            raise ValueError(f"unmapped material index {index} in {voxel_npz}")
        if index >= 0:
            raise ValueError(f"unsupported VoxSlice material {names[index]!r} at index {index}")
    return volume
