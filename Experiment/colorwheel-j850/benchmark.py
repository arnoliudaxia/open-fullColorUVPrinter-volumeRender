"""Time the 550 nm dielectric integrator only, alternating both boundary modes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from time import perf_counter

import drjit as dr
import mitsuba as mi
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = HERE / 'config'
sys.path.insert(0, str(ROOT))
from Render import _voxel_renderer as renderer
from Render.scene_layout import load_scene_layout, resolve_lighting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voxel-npz', type=Path, default=ROOT / 'outputs/colorwheel_flat_tri_j850/voxels.npz')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/colorwheel-j850-replay/benchmark.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    settings = SimpleNamespace(width=1024, height=1024, spp=128, spp_checkpoints=None, max_depth=96,
                               seed=61000, boundary_ior=1.5, boundary_shape='cylinder', x_dpi=600,
                               y_dpi=300, layer_thickness_um=14, material_reference_layer_um=14,
                               scene_units_per_mm=1)
    mapping = renderer.load_material_map(CONFIG / 'material_index.json')
    packed, shape, _ = renderer.load_packed_voxels(args.voxel_npz, set(mapping.values()))
    renderer.validate_shell(packed, shape, mapping['air'], 'cylinder')
    materials = renderer.load_materials(ROOT / 'config/Material', mapping)
    grid, layer, geo = renderer.prepare_geometry(settings, packed, shape, load_scene_layout(CONFIG / 'topdown.json'))
    extent = geo['largest_extent_scene_units']
    modes = ['cylinder', 'voxel']
    report = dict(settings={**vars(settings), 'boundary_shape': modes}, wavelength_nm=550,
                  timing='seconds for one trace_dielectric_band call with sync, no loading or file output')
    for view in ('topdown', 'matched'):
        layout = resolve_lighting(load_scene_layout(CONFIG / f'{view}.json'), 'environment')
        sensor = mi.load_dict(renderer.perspective_description(settings, layout, extent))
        times = {name: [] for name in modes}
        for trial in range(6):
            for name in (modes if trial % 2 == 0 else reversed(modes)):
                settings.boundary_shape = name
                dr.sync_thread()
                start = perf_counter()
                result = renderer.trace_dielectric_band(settings, grid, layer, materials, 15, layout, sensor,
                                                        extent, float(renderer.D65_BAND_AVERAGES[15]), renderer.HG_G)
                dr.sync_thread()
                elapsed = perf_counter() - start
                if not np.isfinite(result).all() or result.max() <= 0:
                    raise RuntimeError(f'Invalid image: {view} / {name}')
                if trial:  # Warm up each boundary once for each camera.
                    times[name].append(elapsed)
        ratio = float(np.median(times['voxel']) / np.median(times['cylinder']))
        report[view] = {**times, 'median_voxel_over_cylinder': ratio}
        print(f'{view}: voxel/cylinder = {ratio:.3f}')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
