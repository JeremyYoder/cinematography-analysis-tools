import unittest
import numpy as np
from PIL import Image
import os
import sys

sys.path.insert(0, os.path.abspath('src'))

from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColorConversions(unittest.TestCase):
    def test_rgb_to_lab_and_back(self):
        rgb = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [0, 0, 0]
        ], dtype=np.uint8)

        lab = rgb_to_lab(rgb)
        self.assertEqual(lab.shape, (5, 3))

        rgb_back = lab_to_rgb(lab)
        diff = np.abs(rgb.astype(np.int16) - rgb_back.astype(np.int16))
        self.assertTrue(np.all(diff <= 2), f"Differences too large:\n{diff}")

    def test_extract_palette(self):
        img_array = np.zeros((100, 100, 3), dtype=np.uint8)
        img_array[:, :, 0] = 255
        img = Image.fromarray(img_array)

        palette = extract_palette(img, n_colors=1)
        self.assertEqual(len(palette), 1)
        r, g, b = palette[0]['rgb']
        self.assertTrue(253 <= r <= 255, f"Expected red, got r={r}")
        self.assertTrue(0 <= g <= 2, f"Expected green~0, got g={g}")
        self.assertTrue(0 <= b <= 2, f"Expected blue~0, got b={b}")

if __name__ == '__main__':
    unittest.main()
