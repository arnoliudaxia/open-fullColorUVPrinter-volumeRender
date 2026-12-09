import json
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from utility.bmp_zip_to_render_voxel import convert


class BmpZipConversionTest(unittest.TestCase):
    def make_zip(self, root, channels, *, with_metadata=False, omit_support=False):
        path = root / 'input.zip'
        with ZipFile(path, 'w') as archive:
            if with_metadata:
                archive.writestr('metadata.json', json.dumps({
                    'requested_dpi': [1200, 600], 'spacing_mm': [0.0212, 0.0423, 0.022],
                }))
            else:
                archive.writestr('config.json', json.dumps({'xdpi': 1200, 'ydpi': 600}))
            for layer in (2, 1):
                for channel in range(1, 9):
                    if channel == 3 and omit_support:
                        continue
                    image = Image.new('1', (3, 2), 255)
                    for point in channels.get((layer, channel), ()):
                        image.putpixel(point, 0)
                    buf = BytesIO()
                    image.save(buf, 'BMP')
                    archive.writestr(f'{layer}/{channel}.bmp', buf.getvalue())
        return path

    def test_layer_order_polarity_and_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_zip(root, {
                (1, 1): [(2, 0)], (1, 3): [(2, 0), (0, 0)],
                (1, 7): [(1, 1)], (1, 8): [(1, 1)],
                (2, 8): [(0, 1)],
            })
            out = root / 'out'
            info = convert(source, out)
            self.assertEqual((info['x_dpi'], info['y_dpi']), (1200, 600))
            self.assertEqual(info['voxel_counts'], {'air': 9, 'blue': 1, 'white': 2})
            self.assertEqual(info['ignored_channels'], [3])
            self.assertEqual(info['material_map'], 'config/Material/diy_material_index.json')
            self.assertFalse((out / 'material_index.json').exists())
            with np.load(out / 'voxels.npz', allow_pickle=False) as data:
                np.testing.assert_array_equal(data['shape_zyx'], [2, 2, 3])
                np.testing.assert_array_equal(data['material_indices_packed'],
                                              [[[64, 0], [0, 1]], [[4, 0], [0, 0]]])

    def test_metadata_zip_without_support_keeps_transparent_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_zip(root, {(1, 5): [(0, 1)], (1, 6): [(0, 1)]},
                                   with_metadata=True, omit_support=True)
            out = root / 'out'
            info = convert(source, out)
            self.assertEqual((info['x_dpi'], info['y_dpi']), (1200, 600))
            self.assertAlmostEqual(info['layer_thickness_um'], 22)
            self.assertEqual(info['voxel_counts'], {'air': 11, 'transparent': 1})
            with np.load(out / 'voxels.npz', allow_pickle=False) as data:
                self.assertEqual(data['material_indices_packed'][0, 0, 0], 5)

    def test_reject_cross_material_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_zip(root, {(1, 1): [(0, 0)], (1, 2): [(0, 0)]})
            with self.assertRaisesRegex(ValueError, 'overlapping masks'):
                convert(source, root / 'out')
