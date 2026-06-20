import unittest
import numpy as np
from PIL import Image
from src.cinematography_tools.color import extract_palette

class TestColor(unittest.TestCase):
    def test_extract_palette_thumbnail_optim(self):
        # Create a large image
        img_arr = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        img_pil = Image.fromarray(img_arr)

        # This should execute much faster than without thumbnail and not run out of memory
        palette = extract_palette(img_arr, sample_size=10000, max_iterations=5)
        self.assertIsInstance(palette, list)
        self.assertTrue(len(palette) <= 5)

        palette_pil = extract_palette(img_pil, sample_size=10000, max_iterations=5)
        self.assertIsInstance(palette_pil, list)
        self.assertTrue(len(palette_pil) <= 5)

if __name__ == '__main__':
    unittest.main()
