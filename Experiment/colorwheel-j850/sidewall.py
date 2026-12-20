"""Compare smooth-cylinder and voxel images; no input photographs required."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from evaluate import HERE, ROOT, LINEAR, R, X, Y, XYZ, de00, lab, load, perspective, project, read, rotate, smooth


def wall_difference(cylinder, voxel):
    # In the oblique view, use only pixels inside the projected bottom disk
    # and outside the projected top. Erode by four pixels to exclude the rim.
    meta = load(cylinder / 'metadata.json')
    mask = Image.new('L', (1024, 1024))
    draw = ImageDraw.Draw(mask)
    t = np.linspace(0, 2 * np.pi, 2048)
    for height, fill in ((-2.506, 1), (2.506, 0)):
        xy = project(meta, np.cos(t), np.sin(t), 1024, height)
        draw.polygon(list(zip(*xy)), fill=fill)
    inside = cv2.erode(np.asarray(mask), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=4)
    a, b = (read(path / 'rgb.png') for path in (cylinder, voxel))
    valid = (inside > 0) & a.any(axis=2) & b.any(axis=2)
    a, b = LINEAR[a[valid]], LINEAR[b[valid]]
    return dict(pixels=len(a), de00_mean=float(de00(lab(a), lab(b)).mean()),
                relative_Y=float((b @ XYZ[1]).mean() / (a @ XYZ[1]).mean() - 1))


def stripes(paths):
    # 320 x 32 common front-sidewall pixels in the matched 1024² camera.
    kernel = np.exp(-0.5 * (np.arange(-12, 13) / 3)**2)
    signals = []
    result = {'region_xyxy': [352, 797, 672, 829], 'trend_sigma_px': 3}
    for name, folder in paths.items():
        meta = load(folder / 'metadata.json')
        y = LINEAR[read(folder / 'rgb.png')[797:829, 352:672]] @ XYZ[1]
        profile = y.mean(axis=0)
        trend = np.convolve(np.pad(profile, 12, mode='symmetric'), kernel / kernel.sum(), mode='valid')
        residual = (profile - trend) / profile.mean()
        result[name] = dict(seed=meta['seed'], relative_std=float(residual.std()))
        signals.append(residual)
    result['voxel_repeat_pearson'] = float(np.corrcoef(signals[-2:])[0, 1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--renders', type=Path, default=ROOT / 'outputs/colorwheel-j850-replay')
    parser.add_argument('--output', type=Path, help='default: <renders>/scores/boundaries.json')
    args = parser.parse_args()
    config = load(HERE / 'config/registration.json')
    x, y = rotate(X, Y, -np.deg2rad(config['registration']['clockwise_rotation_deg']))
    mask = np.hypot(X, Y) <= config['roi_radius']
    analytic = args.renders / 'dielectric_test/depth96/ior150'
    voxel = args.renders / 'voxel_face_test'
    report = {}
    for view in ('topdown', 'matched'):
        for light in ('environment', 'area'):
            name = f'{view}_{light}'
            pair = (analytic / name, voxel / name)
            a, b = (smooth(perspective(folder, x, y), R * config['sigma_radius'])[mask] for folder in pair)
            row = {'face_de00_mean': float(de00(lab(a), lab(b)).mean())}
            if view == 'matched':
                row['sidewall'] = wall_difference(*pair)
            report[name] = row
    report['stripes'] = stripes({'cylinder': analytic / 'matched_environment',
                                 'voxel': voxel / 'matched_environment',
                                 'repeat': voxel / 'repeat_environment'})
    output = args.output or args.renders / 'scores/boundaries.json'
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
