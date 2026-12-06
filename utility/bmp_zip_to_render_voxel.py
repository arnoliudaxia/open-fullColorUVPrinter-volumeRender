#!/usr/bin/env python3
"""Convert a ZIP of numbered print layers (1/1.bmp ... N/8.bmp) to voxel NPZ."""
from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image


# The existing CMYW calibration uses blue.csv for cyan and red.csv for magenta.
CHANNELS = {1: 'blue', 2: 'red', 3: 'support', 4: 'yellow',
            5: 'transparent', 6: 'transparent', 7: 'white', 8: 'white'}
MATERIAL_IDS = {name: i for i, name in enumerate(('air', *dict.fromkeys(CHANNELS.values())))}
MEMBER = re.compile(r'([1-9][0-9]*)/([1-8])\.bmp', re.IGNORECASE)


def read_mask(archive: ZipFile, path: str) -> np.ndarray:
    with Image.open(BytesIO(archive.read(path))) as image:
        if image.format != 'BMP' or image.mode != '1':
            raise ValueError(f'{path}: expected a 1-bit BMP')
        # Black means ink. Flip raster rows so increasing Y points upward.
        return ~np.asarray(image)[::-1, :]


def convert(source: Path, output: Path) -> dict:
    layer_files: dict[int, dict[int, str]] = {}
    raw_counts: Counter[int] = Counter()
    voxel_counts = np.zeros(len(MATERIAL_IDS), dtype=np.int64)
    with ZipFile(source) as archive:
        config = json.loads(archive.read('config.json').decode('utf-8-sig'))
        xdpi, ydpi = (float(config[key]) for key in ('xdpi', 'ydpi'))
        if any(not math.isfinite(dpi) or dpi <= 0 for dpi in (xdpi, ydpi)):
            raise ValueError('config.json must provide positive xdpi and ydpi')
        for member in archive.namelist():
            if not member.lower().endswith('.bmp'):
                continue
            match = MEMBER.fullmatch(member)
            if not match:
                raise ValueError(f'{member}: expected <layer>/<1-8>.bmp')
            layer, channel = map(int, match.groups())
            files = layer_files.setdefault(layer, {})
            if channel in files:
                raise ValueError(f'duplicate BMP for layer {layer}, channel {channel}')
            files[channel] = member
        nz = len(layer_files)
        if not nz or sorted(layer_files) != list(range(1, nz + 1)):
            raise ValueError('expected consecutive layers numbered from 1')
        for layer, files in layer_files.items():
            if files.keys() != CHANNELS.keys():
                raise ValueError(f'layer {layer}: missing channels {sorted(CHANNELS.keys() - files.keys())}')

        ny, nx = read_mask(archive, layer_files[1][1]).shape
        packed = np.empty((nz, ny, (nx + 1) // 2), dtype=np.uint8)
        for layer in range(1, nz + 1):
            indices = np.zeros((ny, nx), dtype=np.uint8)
            for channel, name in CHANNELS.items():
                path = layer_files[layer][channel]
                mask = read_mask(archive, path)
                if mask.shape != indices.shape:
                    raise ValueError(f'{path}: size does not match the first BMP')
                raw_counts[channel] += int(np.count_nonzero(mask))
                idx = MATERIAL_IDS[name]
                if np.any(mask & (indices != 0) & (indices != idx)):
                    raise ValueError(f'{path}: overlapping masks for different materials')
                indices[mask] = idx
            voxel_counts += np.bincount(indices.ravel(), minlength=len(MATERIAL_IDS))
            packed[layer - 1] = indices[:, 0::2]
            packed[layer - 1, :, :nx // 2] |= indices[:, 1::2] << 4

    # Keep air at index zero, and only map assigned materials so absent channels
    # don't require optical calibration files. Assigned support/clear still do.
    names = [name for name, idx in MATERIAL_IDS.items() if idx == 0 or voxel_counts[idx]]
    mapping = {name: i for i, name in enumerate(names)}
    if any(MATERIAL_IDS[name] != idx for name, idx in mapping.items()):
        lookup = np.zeros(256, dtype=np.uint8)
        remap = np.zeros(16, dtype=np.uint8)
        for name, idx in mapping.items():
            remap[MATERIAL_IDS[name]] = idx
        vals = np.arange(256, dtype=np.uint8)
        lookup[:] = remap[vals & 15] | (remap[vals >> 4] << 4)
        for layer in packed:
            layer[:] = lookup[layer]

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'voxels.npz', material_indices_packed=packed,
                        shape_zyx=np.array([nz, ny, nx], dtype=np.uint32),
                        bits_per_index=np.uint8(4))
    material_map = {'bits_per_index': 4, 'material_to_index': mapping}
    (output / 'material_index.json').write_text(json.dumps(material_map, indent=2) + '\n')
    metadata = {
        'source': str(source.resolve()), 'shape_zyx': [nz, ny, nx],
        'x_dpi': xdpi, 'y_dpi': ydpi, 'layer_thickness_um': None,
        'z_order': 'layer 1 at z=0', 'y_order': 'BMP bottom row at y=0',
        'bmp_set_pixels': {str(channel): raw_counts[channel] for channel in CHANNELS},
        'voxel_counts': {name: int(voxel_counts[MATERIAL_IDS[name]]) for name in names},
    }
    (output / 'conversion_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_path', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    try:
        metadata = convert(args.zip_path, args.output_dir)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'Conversion failed: {exc}\n')
    print(f"ZYX={metadata['shape_zyx']} | X/Y DPI={metadata['x_dpi']:g}/{metadata['y_dpi']:g}")
    print(f"Voxel counts: {metadata['voxel_counts']}")
    print(f'Converted files: {args.output_dir}')


if __name__ == '__main__':
    main()
