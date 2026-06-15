import unittest
import numpy as np
from src.cinematography_tools.color import extract_palette, rgb_to_lab, lab_to_rgb

class TestColors(unittest.TestCase):
    def test_rgb_lab_roundtrip(self):
        rgb_original = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 0, 0]], dtype=np.uint8)
        lab = rgb_to_lab(rgb_original)
        rgb_restored = lab_to_rgb(lab)
        # Should be within 1 due to rounding
        diff = np.abs(rgb_original.astype(int) - rgb_restored.astype(int))
        self.assertTrue(np.all(diff <= 1))

    def test_extract_palette(self):
        arr = np.zeros((10, 10, 3), dtype=np.uint8)
        arr[:] = [255, 0, 0]
        pal = extract_palette(arr, n_colors=1)
        self.assertEqual(len(pal), 1)
        self.assertEqual(pal[0]["percentage"], 100.0)
        # Check Red
        self.assertTrue(pal[0]["rgb"][0] >= 253)

if __name__ == '__main__':
    unittest.main()
