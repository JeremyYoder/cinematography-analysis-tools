import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):
    def test_rgb_to_lab(self):
        # Red color
        rgb = np.array([[255, 0, 0]])
        lab = rgb_to_lab(rgb)

        # Expected LAB for pure red is roughly [53.24, 80.09, 67.20]
        # Allow small numerical differences
        expected_lab = np.array([[53.24, 80.09, 67.20]])

        np.testing.assert_allclose(lab, expected_lab, atol=1.0)

    def test_lab_to_rgb(self):
        lab = np.array([[53.24, 80.09, 67.20]])
        rgb = lab_to_rgb(lab)

        # We expect [255, 0, 0], allow off-by-one errors from uint8 casting/clipping
        expected_rgb = np.array([[255, 0, 0]])

        np.testing.assert_allclose(rgb, expected_rgb, atol=2)

    def test_extract_palette(self):
        # Create a solid white 100x100 image
        img = Image.new("RGB", (100, 100), (255, 255, 255))

        palette = extract_palette(img, n_colors=1)

        self.assertEqual(len(palette), 1)
        self.assertIn(palette[0]["hex"], ["#ffffff", "#fefefe"]) # Accounting for color space conversion approximations
        self.assertEqual(palette[0]["percentage"], 100.0)

if __name__ == "__main__":
    unittest.main()
