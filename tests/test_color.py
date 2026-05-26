import unittest
import numpy as np
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):

    def test_rgb_to_lab(self):
        # Test basic colors
        # Note: We anticipate slight off-by-one errors / rounding differences
        rgb = np.array([
            [255, 0, 0],   # Red
            [0, 255, 0],   # Green
            [0, 0, 255],   # Blue
            [255, 255, 255], # White
            [0, 0, 0]      # Black
        ], dtype=np.uint8)

        lab = rgb_to_lab(rgb)

        # Expected L*a*b* values approximately (D65)
        # Red: 53.24, 80.09, 67.20
        # Green: 87.73, -86.18, 83.18
        # Blue: 32.29, 79.18, -107.86
        # White: 100.0, 0.0, 0.0
        # Black: 0.0, 0.0, 0.0

        self.assertEqual(lab.shape, (5, 3))

        # Check ranges
        # L* is between 0 and 100
        self.assertTrue(np.all((lab[:, 0] >= -1) & (lab[:, 0] <= 101)))

        # Check white
        np.testing.assert_allclose(lab[3], [100.0, 0.0, 0.0], atol=1.0)

        # Check black
        np.testing.assert_allclose(lab[4], [0.0, 0.0, 0.0], atol=1.0)

        # Check pure red roughly
        self.assertTrue(lab[0, 0] > 40 and lab[0, 0] < 60)
        self.assertTrue(lab[0, 1] > 70)
        self.assertTrue(lab[0, 2] > 50)

    def test_lab_to_rgb(self):
        # Round trip
        original_rgb = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [0, 0, 0],
            [128, 128, 128]
        ], dtype=np.uint8)

        lab = rgb_to_lab(original_rgb)
        reconstructed_rgb = lab_to_rgb(lab)

        self.assertEqual(reconstructed_rgb.shape, (6, 3))

        # Use a tolerance for RGB rounding differences (off by one or two is common)
        np.testing.assert_allclose(reconstructed_rgb, original_rgb, atol=2.0)

    def test_extract_palette(self):
        # Create a synthetic image: 100x100 mostly red, some blue
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:80, :] = [255, 0, 0] # 80% red
        img[80:, :] = [0, 0, 255] # 20% blue

        palette = extract_palette(img, n_colors=2, sample_size=10000, max_iterations=10)

        self.assertEqual(len(palette), 2)

        # Most dominant color should be red
        dominant = palette[0]
        self.assertIn('rgb', dominant)
        self.assertIn('lab', dominant)
        self.assertIn('hex', dominant)
        self.assertIn('percentage', dominant)

        # Check RGB is roughly red
        r, g, b = dominant['rgb']
        self.assertTrue(r > 200 and g < 50 and b < 50)

        # Check percentage is roughly 80%
        self.assertTrue(70.0 < dominant['percentage'] < 90.0)

        # Second color should be roughly blue
        second = palette[1]
        r, g, b = second['rgb']
        self.assertTrue(r < 50 and g < 50 and b > 200)

if __name__ == '__main__':
    unittest.main()
