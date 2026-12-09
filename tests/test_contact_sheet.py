from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from utility.contact_sheet import save_contact_sheet


class ContactSheetTest(unittest.TestCase):
    def test_order_aspect_ratio_and_empty_tile(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            views = []
            for i, color in enumerate(("red", "green", "blue")):
                path = root / f"{i}.png"
                Image.new("RGB", (80, 40), color).save(path)
                views.append((f"view {i}", path))
            output = root / "contact_sheet.png"
            save_contact_sheet(output, views)
            with Image.open(output) as sheet:
                self.assertEqual(sheet.size, (800, 844))
                self.assertEqual(sheet.getpixel((200, 222)), (255, 0, 0))
                self.assertEqual(sheet.getpixel((600, 222)), (0, 128, 0))
                self.assertEqual(sheet.getpixel((200, 644)), (0, 0, 255))
                self.assertEqual(sheet.getpixel((600, 644)), (24, 24, 24))
                self.assertEqual(sheet.getpixel((200, 25)), (24, 24, 24))
