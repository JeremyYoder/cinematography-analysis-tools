import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette, extract_palettes_batch

class TestColor(unittest.TestCase):
    def test_rgb_to_lab_and_back(self):
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        rgb_recovered = lab_to_rgb(lab)

        # Test approximate equivalence because of rounding in conversions
        for i in range(3):
            for j in range(3):
                self.assertTrue(abs(int(rgb[i, j]) - int(rgb_recovered[i, j])) <= 1)

    def test_extract_palette_numpy(self):
        # Create a synthetic image
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:50, :] = [255, 0, 0] # Red
        img[50:, :] = [0, 0, 255] # Blue

        palette = extract_palette(img, n_colors=2, sample_size=100)
        self.assertEqual(len(palette), 2)
        self.assertIn("hex", palette[0])
        self.assertIn("percentage", palette[0])
        self.assertIn("rgb", palette[0])
        self.assertIn("lab", palette[0])

        # Check if the percentages are roughly 50/50.
        # Since sample_size=100 is small and uses np.random.choice,
        # it might deviate more than 5%. Allow 20% deviation.
        percentages = [p["percentage"] for p in palette]
        for p in percentages:
            self.assertTrue(abs(p - 50.0) < 20.0)

    def test_extract_palettes_batch_error(self):
        res = extract_palettes_batch([Path("non_existent_file.jpg")], n_colors=2)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["file"], "non_existent_file.jpg")
        self.assertIn("error", res[0])
        self.assertEqual(res[0]["palette"], [])

if __name__ == '__main__':
    unittest.main()
