"""Bundle the approved sample stacks and raw DS-210 spectra into one offline HTML file."""

import argparse
import json
import math
from pathlib import Path

from prepare_sample import DATA, WL, measurement

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = DATA.with_suffix('.layers.json')
INKS = {'Y': '黄', 'M': '红', 'C': '蓝', 'K': '黑', 'W': '白', 'E': '透明'}


def describe(stack):
    names, parts = [], []
    for layer in stack:
        mix, count = layer['fractions'], layer['count']
        if (type(count) is not int or count <= 0 or not mix or not all(v > 0 for v in mix.values())
                or not math.isclose(sum(mix.values()), 1)):
            raise ValueError(f'Invalid layer: {layer}')
        ink = (INKS[next(iter(mix))] if len(mix) == 1 else
               ' + '.join(f'{v * 100:g}% {INKS[k]}' for k, v in mix.items()))
        names.append(ink)
        parts.append(f'{count} 层{ink}' if len(mix) == 1 else f'{count} 层（{ink}）')
    if len(names) == 1:
        family = '纯' + names[0] if len(stack[0]['fractions']) == 1 else '混合'
    else:
        family = '覆'.join(names)
    return family, ' → '.join(parts)


def payload(manifest):
    config = json.loads(manifest.read_text(encoding='utf-8-sig'))
    if config['id_column'] != 'name' or config['layer_order'] != 'top_to_bottom':
        raise ValueError('Expected stacks keyed by name, viewed from top to bottom')
    csv_file = manifest.parent / config['source_csv']
    samples = []
    references = config.get('view_only_samples', {})
    if references.keys() & config['samples'].keys():
        raise ValueError('A view-only measurement cannot also be a fitting sample')
    for name, item in (config['samples'] | references).items():
        # Only names in the manifest participate; do not infer ink ratios from CSV names.
        m = measurement(csv_file, name)
        stack, backing = item['layers'], item['backing']
        if backing not in ('air', 'reflector'):
            raise ValueError(f'{name}: unknown backing {backing}')
        family, recipe = describe(stack)
        if name in references:
            if len(stack) == 2 and stack[1]['fractions'] == {'W': 1}:
                family += f" · 白底{stack[1]['count']}层"
            recipe += '（仅对照，不参与拟合）'
        samples.append(dict(name=name, family=family, recipe=recipe, count=stack[0]['count'],
                            backing=backing, hex=m['hex'], lab=m['instrument_lab'],
                            values=[round(v * 100, 8) for v in m['reflectance']]))
    if not samples:
        raise ValueError('No sample stacks to display')
    return dict(samples=samples, wavelengths=WL.tolist(), pitch=config['layer_thickness_um'],
                source=csv_file.name, manifest=manifest.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output', type=Path, help='Default: next to the manifest, named after the CSV')
    parser.add_argument('--force', action='store_true', help='Replace an existing HTML viewer')
    args = parser.parse_args()
    data = payload(args.manifest)
    output = args.output or (args.manifest.parent / data['source']).with_suffix('.html')
    if output.suffix.lower() != '.html':
        parser.error('--output must end in .html')
    template = (HERE / 'spectrum_viewer.html.in').read_text(encoding='utf-8')
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w' if args.force else 'x', encoding='utf-8') as f:
        f.write(template.replace('__DATA__', encoded))
    print(f"{output.resolve()} — {len(data['samples'])} samples × {len(WL)} bands")


if __name__ == '__main__':
    main()
