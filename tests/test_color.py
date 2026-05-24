import unittest
import numpy as np
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):
    def test_rgb_to_lab(self):
        # Test basic colors, allowing for some small numerical differences
        rgb = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0]])
        lab = rgb_to_lab(rgb)

        # Black should be L=0, a=0, b=0
        self.assertTrue(np.allclose(lab[0], [0, 0, 0], atol=1e-4))

        # White should be roughly L=100, a=0, b=0
        self.assertTrue(np.allclose(lab[1], [100, 0, 0], atol=1e-4))

    def test_lab_to_rgb(self):
        # Roundtrip test
        rgb_orig = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]])
        lab = rgb_to_lab(rgb_orig)
        rgb_restored = lab_to_rgb(lab)

        # Check roundtrip to within 1-2 units due to quantization/rounding
        diff = np.abs(rgb_orig.astype(int) - rgb_restored.astype(int))
        self.assertTrue(np.all(diff <= 2))

if __name__ == '__main__':
    unittest.main()
