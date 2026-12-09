"""Compose a labeled preview from rendered PNGs, in the supplied order."""

from collections.abc import Sequence
from math import isqrt
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def save_contact_sheet(output: Path, views: Sequence[tuple[str, Path]]) -> None:
    """Save a near-square grid with 400×400 image tiles and view labels."""
    count = len(views)
    if not count:
        raise ValueError("A contact sheet requires at least one image")
    columns = isqrt(count - 1) + 1
    rows = (count + columns - 1) // columns
    tile, header = 400, 22
    canvas = Image.new("RGB", (columns * tile, rows * (tile + header)), "#181818")
    draw = ImageDraw.Draw(canvas)
    for index, (label, path) in enumerate(views):
        x = index % columns * tile
        y = index // columns * (tile + header)
        with Image.open(path) as image:
            preview = ImageOps.contain(image.convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(preview, (x + (tile - preview.width) // 2, y + header + (tile - preview.height) // 2))
        draw.text((x + 10, y + 4), label, fill="white")
    canvas.save(output)
