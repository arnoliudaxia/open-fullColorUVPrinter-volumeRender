"""Build and serve a self-contained camera editor for a material-indexed voxel NPZ."""
import argparse
import base64
import json
from pathlib import Path
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import webbrowser

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))

from Render.scene_layout import euler_rotation_matrix_xyz, load_scene_layout


def sample_grid(archive, mapping, pitch, resolution):
    """Sample at cell centers without unpacking a potentially billion-voxel array."""
    nz, ny, nx = map(int, archive['shape_zyx'])
    packed = archive['material_indices_packed']
    if (int(archive['bits_per_index']) != 4 or packed.dtype != np.uint8 or
            packed.shape != (nz, ny, (nx + 1) // 2) or min(nx, ny, nz) <= 0):
        raise ValueError('Expected a packed 4-bit voxel NPZ')
    shape = np.array([nx, ny, nz])
    extent = shape * pitch
    counts = np.clip(np.rint(resolution * extent / extent.max()).astype(int), 1, shape)
    x, y, z = [((np.arange(n) + .5) * size / n).astype(int)
               for n, size in zip(counts, shape)]
    data = packed[np.ix_(z, y, x // 2)]
    indices = (data >> ((x % 2) * 4).astype(np.uint8)) & 15
    missing = set(np.unique(indices).tolist()) - set(mapping.values())
    if missing:
        raise ValueError(f'Material indices {missing} missing from --material-map')
    # Some maps have no air: index zero can be solid white.
    solid = indices != mapping.get('air', -1)
    if 'density' in archive.files:
        solid &= archive['density'][np.ix_(z, y, x)] > 0
    if not solid.any():
        raise ValueError('Empty preview; check material map or increase --resolution')
    return solid, extent


def surface(grid, extent, layout):
    """Surface nets: one vertex per mixed cell, one quad per sign-changing edge."""
    padded = np.pad(grid, 1)
    shape = np.array(grid.shape) + 1
    count = np.zeros(shape, np.uint8)
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    for corner in corners:
        count += padded[tuple(slice(i, i + n) for i, n in zip(corner, shape))]
    cells = np.argwhere((count > 0) & (count < 8))
    ids = np.empty(shape, np.int32)
    ids[tuple(cells.T)] = np.arange(len(cells))
    # Average the edge midpoints at each cell; also accumulate outward gradients.
    positions = np.zeros(cells.shape)
    normals = np.zeros_like(positions)
    weights = np.zeros(len(cells))
    faces = []
    axes = np.eye(3, dtype=int)
    for axis, step in enumerate(axes):
        for c in corners[corners[:, axis] == 0]:
            sign = (padded[tuple((cells + c).T)].astype(np.int8)
                    - padded[tuple((cells + c + step).T)])
            positions += abs(sign[:, None]) * (c + step / 2 - .5)
            normals[:, axis] += sign
            weights += abs(sign)
        edge = np.argwhere(np.diff(padded, axis=axis))
        a, b = axes[(axis + 1) % 3], axes[(axis + 2) % 3]
        quad = np.stack([ids[tuple((edge - offset).T)] for offset in (0, a, a+b, b)], axis=1)
        faces.append(quad[:, [0, 1, 2, 0, 2, 3]])
    scale = extent / extent.max()
    xyz = ((cells + positions / weights[:, None]) / grid.shape - .5)[:, ::-1] * scale
    rotation = np.array(euler_rotation_matrix_xyz(layout.volume_rotation_degrees_xyz))
    xyz = xyz @ rotation.T + layout.volume_center
    normal = normals[:, ::-1] * grid.shape[::-1] / scale
    # Smooth shading across neighboring vertices without moving the silhouette.
    neighbors = np.concatenate([quads[:, [0, 1, 2, 5]] for quads in faces])
    for _ in range(2):
        average = normal[neighbors].mean(axis=1)
        for k in range(4):
            np.add.at(normal, neighbors[:, k], average)
    normal = normal @ rotation.T
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    return np.column_stack((xyz, normal)).astype('<f4'), np.concatenate(faces).astype('<u4')


def serve(page, host, port, open_browser):
    # Only expose the generated page, never adjacent print data or scene files.
    class Viewer(BaseHTTPRequestHandler):
        def do_HEAD(self):
            if self.path.partition('?')[0] not in ('/', '/index.html'):
                self.send_error(404)
                return False
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(page)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return True

        def do_GET(self):
            if self.do_HEAD():
                self.wfile.write(page)

    with ThreadingHTTPServer((host, port), Viewer) as server:
        address = '127.0.0.1' if host == '0.0.0.0' else host
        url = f'http://{address}:{server.server_port}/'
        print(f'Voxel viewer: {url}  (Ctrl+C to stop)', flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nServer stopped.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voxel-npz', type=Path, required=True)
    parser.add_argument('--material-map', type=Path, default=ROOT/'config/Material/material_index.json')
    parser.add_argument('--scene-config', type=Path, default=ROOT/'config/Scene/default_scene_layout.json')
    parser.add_argument('--xy-dpi', type=float, default=300)
    parser.add_argument('--x-dpi', type=float)
    parser.add_argument('--y-dpi', type=float)
    parser.add_argument('--layer-thickness-um', type=float, default=14)
    parser.add_argument('--resolution', type=int, default=192, help='Longest preview grid axis')
    parser.add_argument('--output', type=Path, default=Path('outputs/camera.html'))
    parser.add_argument('--host', default='127.0.0.1', help='HTTP bind address; use 0.0.0.0 for LAN access')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true', help='do not open the hosted page automatically')
    parser.add_argument('--no-serve', action='store_true', help='only generate the standalone HTML')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('Expected --port 0..65535')
    x = args.xy_dpi if args.x_dpi is None else args.x_dpi
    y = args.xy_dpi if args.y_dpi is None else args.y_dpi
    if not all(np.isfinite(v) and v > 0 for v in (x, y, args.layer_thickness_um)):
        parser.error('DPI and layer thickness must be positive')
    if not 16 <= args.resolution <= 384 or args.output.suffix.lower() != '.html':
        parser.error('Expected --resolution 16..384 and an .html output')
    layout = load_scene_layout(args.scene_config)
    mapping = json.loads(args.material_map.read_text(encoding='utf8'))['material_to_index']
    with np.load(args.voxel_npz) as archive:
        grid, extent = sample_grid(archive, mapping, [25.4/x, 25.4/y, args.layer_thickness_um/1000], args.resolution)
    vertices, faces = surface(grid, extent, layout)
    payload = dict(scene=layout.to_dict(), name=str(args.voxel_npz), extent=extent.tolist(),
                   vertices=base64.b64encode(vertices.tobytes()).decode(),
                   faces=base64.b64encode(faces.tobytes()).decode())
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    page = template.replace('__MODEL__', json.dumps(payload).replace('<', r'\u003c')).encode('utf8')
    args.output.write_bytes(page)
    print(f'{len(vertices):,} vertices · {args.output.resolve()}')
    if not args.no_serve:
        try:
            serve(page, args.host, args.port, not args.no_browser)
        except OSError as exc:
            parser.error(f'Cannot serve on {args.host}:{args.port}: {exc}')


if __name__ == '__main__':
    main()
