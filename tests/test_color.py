import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):
    def test_rgb_to_lab_black(self):
        rgb = np.array([[0, 0, 0]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        self.assertAlmostEqual(lab[0, 0], 0, places=1)
        self.assertAlmostEqual(lab[0, 1], 0, places=1)
        self.assertAlmostEqual(lab[0, 2], 0, places=1)

    def test_rgb_to_lab_white(self):
        rgb = np.array([[255, 255, 255]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        self.assertAlmostEqual(lab[0, 0], 100, places=1)
        self.assertAlmostEqual(lab[0, 1], 0, places=1)
        self.assertAlmostEqual(lab[0, 2], 0, places=1)

    def test_lab_to_rgb_black(self):
        lab = np.array([[0, 0, 0]], dtype=np.float64)
        rgb = lab_to_rgb(lab)
        self.assertEqual(rgb[0, 0], 0)
        self.assertEqual(rgb[0, 1], 0)
        self.assertEqual(rgb[0, 2], 0)

    def test_lab_to_rgb_white(self):
        lab = np.array([[100, 0, 0]], dtype=np.float64)
        rgb = lab_to_rgb(lab)
        # It should be close to 255
        self.assertTrue(rgb[0, 0] >= 254)
        self.assertTrue(rgb[0, 1] >= 254)
        self.assertTrue(rgb[0, 2] >= 254)

    def test_extract_palette_red_image(self):
        img = Image.new('RGB', (10, 10), color=(255, 0, 0))
        palette = extract_palette(img, n_colors=1)
        self.assertEqual(len(palette), 1)
        # Check if the extracted color is roughly red
        r, g, b = palette[0]['rgb']
        self.assertTrue(r > 200)
        self.assertTrue(g < 50)
        self.assertTrue(b < 50)

if __name__ == '__main__':
    unittest.main()
