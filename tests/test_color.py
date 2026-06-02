import unittest
import numpy as np
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):
    def test_rgb_to_lab(self):
        # Black
        rgb_black = np.array([[0, 0, 0]])
        lab_black = rgb_to_lab(rgb_black)
        self.assertAlmostEqual(lab_black[0, 0], 0.0, places=1)
        self.assertAlmostEqual(lab_black[0, 1], 0.0, places=1)
        self.assertAlmostEqual(lab_black[0, 2], 0.0, places=1)

        # White
        rgb_white = np.array([[255, 255, 255]])
        lab_white = rgb_to_lab(rgb_white)
        self.assertAlmostEqual(lab_white[0, 0], 100.0, places=1)
        self.assertAlmostEqual(lab_white[0, 1], 0.0, places=1)
        self.assertAlmostEqual(lab_white[0, 2], 0.0, places=1)

        # Red
        rgb_red = np.array([[255, 0, 0]])
        lab_red = rgb_to_lab(rgb_red)
        self.assertTrue(lab_red[0, 0] > 40) # L* is somewhat bright
        self.assertTrue(lab_red[0, 1] > 70) # a* is very positive (red)
        self.assertTrue(lab_red[0, 2] > 40) # b* is positive (yellowish)

    def test_lab_to_rgb(self):
        # Test reversing the conversion with absolute tolerance of 1 for rounding
        original_rgbs = np.array([
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255]
        ])

        lab_vals = rgb_to_lab(original_rgbs)
        recovered_rgbs = lab_to_rgb(lab_vals)

        for orig, recovered in zip(original_rgbs, recovered_rgbs):
            for o, r in zip(orig, recovered):
                self.assertTrue(abs(int(o) - int(r)) <= 1, f"Orig: {o}, Recov: {r}")

    def test_extract_palette(self):
        # Create a synthetic image: 10x10 pure red image
        synthetic_red = np.zeros((10, 10, 3), dtype=np.uint8)
        synthetic_red[:, :] = [255, 0, 0]

        # We need scikit-learn for this
        palette = extract_palette(synthetic_red, n_colors=1)

        self.assertIsInstance(palette, list)
        self.assertEqual(len(palette), 1)

        dominant_color = palette[0]
        self.assertIn('rgb', dominant_color)
        self.assertIn('lab', dominant_color)
        self.assertIn('hex', dominant_color)
        self.assertIn('percentage', dominant_color)

        # Check percentage is 100
        self.assertEqual(dominant_color['percentage'], 100.0)

        # Check color is roughly red
        r, g, b = dominant_color['rgb']
        self.assertTrue(r > 250)
        self.assertTrue(g < 5)
        self.assertTrue(b < 5)

if __name__ == '__main__':
    unittest.main()
