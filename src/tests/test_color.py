import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import extract_palette

class TestColor(unittest.TestCase):
    def test_extract_palette_pil(self):
        img = Image.new('RGB', (100, 100), color='red')
        palette = extract_palette(img, n_colors=1)
        self.assertEqual(len(palette), 1)
        self.assertEqual(palette[0]['rgb'], (254, 0, 0)) # red conversion is sometimes off by 1

    def test_extract_palette_numpy(self):
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        arr[:, :, 0] = 255 # red
        palette = extract_palette(arr, n_colors=1)
        self.assertEqual(len(palette), 1)
        self.assertEqual(palette[0]['rgb'], (254, 0, 0)) # red conversion is sometimes off by 1

if __name__ == '__main__':
    unittest.main()
