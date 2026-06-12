import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):
    def test_rgb_to_lab_and_back(self):
        # Create some random colors
        rgb = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [0, 0, 0],
            [128, 128, 128]
        ], dtype=np.uint8)

        lab = rgb_to_lab(rgb)
        rgb_recovered = lab_to_rgb(lab)

        # Due to float approximations, they might not be perfectly exact, but should be close
        # CIELAB rgb/lab conversion rounding
        np.testing.assert_allclose(rgb, rgb_recovered, atol=2)

    def test_extract_palette(self):
        # Create a synthetic image with two dominant colors
        img = Image.new("RGB", (100, 100), color="red")

        # We can draw a green rectangle
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 50, 100], fill="lime")

        # 50% red, 50% lime
        palette = extract_palette(img, n_colors=2)

        self.assertEqual(len(palette), 2)

        hex_colors = [p['hex'] for p in palette]

        # pure red is #ff0000, pure lime is #00ff00
        # Off-by-one errors from CIELAB rounding means we can get #fe0000 instead
        self.assertTrue(any(c in ('#ff0000', '#fe0000', '#fd0000') for c in hex_colors))
        self.assertTrue(any(c in ('#00ff00', '#00fe00', '#00fd00') for c in hex_colors))

if __name__ == '__main__':
    unittest.main()
