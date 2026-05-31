import unittest
import numpy as np
from cinematography_tools.color import rgb_to_lab, lab_to_rgb

class TestColor(unittest.TestCase):
    def test_rgb_to_lab_and_back(self):
        # Red
        rgb = np.array([[255, 0, 0]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        rgb_back = lab_to_rgb(lab)

        # Test for approximate equality due to rounding differences
        diff = np.abs(rgb.astype(int) - rgb_back.astype(int))
        self.assertTrue(np.all(diff <= 1), f"Difference too large: {rgb} vs {rgb_back}")

        # White
        rgb = np.array([[255, 255, 255]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        rgb_back = lab_to_rgb(lab)
        diff = np.abs(rgb.astype(int) - rgb_back.astype(int))
        self.assertTrue(np.all(diff <= 1), f"Difference too large: {rgb} vs {rgb_back}")

        # Black
        rgb = np.array([[0, 0, 0]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        rgb_back = lab_to_rgb(lab)
        diff = np.abs(rgb.astype(int) - rgb_back.astype(int))
        self.assertTrue(np.all(diff <= 1), f"Difference too large: {rgb} vs {rgb_back}")

    def test_extract_palette(self):
        from cinematography_tools.color import extract_palette
        from PIL import Image

        # Create a simple 10x10 image with half red, half blue
        img_arr = np.zeros((10, 10, 3), dtype=np.uint8)
        img_arr[:5, :, 0] = 255  # Red top half
        img_arr[5:, :, 2] = 255  # Blue bottom half
        img = Image.fromarray(img_arr)

        palette = extract_palette(img, n_colors=2)

        self.assertEqual(len(palette), 2)

        # Check that we have roughly a red and a blue color in the palette
        # Converting Lab -> RGB -> Lab back and forth can lead to slight rounding
        # So we check if it is within an acceptable color hex
        hex_colors = [p['hex'] for p in palette]
        self.assertTrue(any(h.startswith('#f') and h.endswith('0000') for h in hex_colors)) # Approx red
        self.assertTrue(any(h.startswith('#0000f') for h in hex_colors)) # Approx blue

        # Check percentage roughly
        for p in palette:
            self.assertAlmostEqual(p['percentage'], 50.0, delta=5.0)

if __name__ == "__main__":
    unittest.main()
