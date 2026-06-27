import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import extract_palette

class TestColorOptimization(unittest.TestCase):
    def test_extract_palette_preserves_output(self):
        # Create a tiny 10x10 image with a solid color
        img = Image.new('RGB', (10, 10), color='red')

        # Test PIL Image input
        palette = extract_palette(img, n_colors=1)
        self.assertEqual(len(palette), 1)
        self.assertEqual(palette[0]['rgb'], (254, 0, 0)) # Red slightly altered by CIELAB conv

        # Test numpy input
        arr = np.array(img)
        palette_arr = extract_palette(arr, n_colors=1)
        self.assertEqual(len(palette_arr), 1)
        self.assertEqual(palette_arr[0]['rgb'], (254, 0, 0))

if __name__ == '__main__':
    unittest.main()
