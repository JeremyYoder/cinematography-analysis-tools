import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):
    def test_rgb_to_lab(self):
        # Red
        rgb = np.array([[255, 0, 0]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)

        # Expected lab for pure red is roughly [53.24, 80.09, 67.20]
        # We allow for approximate matching
        self.assertEqual(lab.shape, (1, 3))
        self.assertTrue(50 < lab[0, 0] < 55)
        self.assertTrue(78 < lab[0, 1] < 82)
        self.assertTrue(65 < lab[0, 2] < 69)

    def test_lab_to_rgb(self):
        # Pure red approx LAB
        lab = np.array([[53.24, 80.09, 67.20]])
        rgb = lab_to_rgb(lab)

        self.assertEqual(rgb.shape, (1, 3))
        # Allow for off-by-one errors in uint8 conversion
        self.assertTrue(250 <= rgb[0, 0] <= 255)
        self.assertTrue(0 <= rgb[0, 1] <= 5)
        self.assertTrue(0 <= rgb[0, 2] <= 5)

    def test_extract_palette(self):
        # Create a mock image with known colors
        img = Image.new("RGB", (100, 100), color="red")

        palette = extract_palette(img, n_colors=3)

        self.assertIsInstance(palette, list)
        self.assertTrue(0 < len(palette) <= 3)

        for p in palette:
            self.assertIn('rgb', p)
            self.assertIn('lab', p)
            self.assertIn('hex', p)
            self.assertIn('percentage', p)

        # The most dominant color should be red-ish
        r, g, b = palette[0]['rgb']
        self.assertTrue(r > 200)
        self.assertTrue(g < 50)
        self.assertTrue(b < 50)

if __name__ == '__main__':
    unittest.main()
