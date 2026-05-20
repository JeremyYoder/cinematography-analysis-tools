import unittest
import numpy as np
from PIL import Image
from pathlib import Path
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):

    def test_rgb_to_lab(self):
        # White
        white = np.array([[255, 255, 255]], dtype=np.uint8)
        lab = rgb_to_lab(white)
        self.assertAlmostEqual(lab[0, 0], 100.0, places=1)
        self.assertAlmostEqual(lab[0, 1], 0.0, places=1)
        self.assertAlmostEqual(lab[0, 2], 0.0, places=1)

        # Black
        black = np.array([[0, 0, 0]], dtype=np.uint8)
        lab = rgb_to_lab(black)
        self.assertAlmostEqual(lab[0, 0], 0.0, places=1)
        self.assertAlmostEqual(lab[0, 1], 0.0, places=1)
        self.assertAlmostEqual(lab[0, 2], 0.0, places=1)

    def test_lab_to_rgb(self):
        # White
        white_lab = np.array([[100.0, 0.0, 0.0]])
        rgb = lab_to_rgb(white_lab)
        self.assertTrue(abs(int(rgb[0, 0]) - 255) <= 1)
        self.assertTrue(abs(int(rgb[0, 1]) - 255) <= 1)
        self.assertTrue(abs(int(rgb[0, 2]) - 255) <= 1)

        # Black
        black_lab = np.array([[0.0, 0.0, 0.0]])
        rgb = lab_to_rgb(black_lab)
        self.assertEqual(rgb[0, 0], 0)
        self.assertEqual(rgb[0, 1], 0)
        self.assertEqual(rgb[0, 2], 0)

    def test_rgb_to_lab_to_rgb(self):
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        rgb_back = lab_to_rgb(lab)

        # Check if they are close enough
        np.testing.assert_allclose(rgb, rgb_back, atol=2) # some precision loss

    def test_extract_palette(self):
        # Create a test image with dominant red and blue
        img_array = np.zeros((100, 100, 3), dtype=np.uint8)
        img_array[:, :50] = [255, 0, 0]  # Red half
        img_array[:, 50:] = [0, 0, 255]  # Blue half
        img = Image.fromarray(img_array)

        palette = extract_palette(img, n_colors=2)
        self.assertEqual(len(palette), 2)

        # Check if the extracted colors are close to red and blue
        extracted_colors = [p['rgb'] for p in palette]

        # One of them should be very close to [255, 0, 0]
        red_dists = [np.linalg.norm(np.array(c) - np.array([255, 0, 0])) for c in extracted_colors]
        self.assertTrue(min(red_dists) < 5)

        # One of them should be very close to [0, 0, 255]
        blue_dists = [np.linalg.norm(np.array(c) - np.array([0, 0, 255])) for c in extracted_colors]
        self.assertTrue(min(blue_dists) < 5)

if __name__ == '__main__':
    unittest.main()
