import unittest
import numpy as np
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):
    def test_rgb_lab_roundtrip(self):
        rgb_original = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]])
        lab = rgb_to_lab(rgb_original)
        rgb_restored = lab_to_rgb(lab)
        diff = np.abs(rgb_original.astype(int) - rgb_restored.astype(int))
        self.assertTrue(np.all(diff <= 1), "RGB to LAB to RGB roundtrip failed to match original RGB within tolerance")

    def test_extract_palette(self):
        red_pixels = np.tile([255, 0, 0], (50, 1))
        blue_pixels = np.tile([0, 0, 255], (50, 1))
        pixels = np.vstack((red_pixels, blue_pixels))
        palette = extract_palette(pixels, n_colors=2, sample_size=100)
        self.assertEqual(len(palette), 2)
        rgb_colors = [p["rgb"] for p in palette]
        has_red = any(abs(c[0] - 255) <= 1 and c[1] <= 1 and c[2] <= 1 for c in rgb_colors)
        has_blue = any(c[0] <= 1 and c[1] <= 1 and abs(c[2] - 255) <= 1 for c in rgb_colors)
        self.assertTrue(has_red and has_blue, "Extracted palette missing expected red or blue dominant colors")

if __name__ == "__main__":
    unittest.main()
