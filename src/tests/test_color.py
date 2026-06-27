import unittest
from pathlib import Path
from PIL import Image
import numpy as np

from cinematography_tools.color import extract_palette

class TestColor(unittest.TestCase):
    def test_extract_palette_pil(self):
        img = Image.new('RGB', (100, 100), color='red')
        palette = extract_palette(img, n_colors=1, sample_size=100)
        self.assertEqual(len(palette), 1)
        self.assertEqual(palette[0]['rgb'], (254, 0, 0)) # because of color conversion precision

    def test_extract_palette_numpy(self):
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        arr[:, :] = [0, 255, 0]
        palette = extract_palette(arr, n_colors=1, sample_size=100)
        self.assertEqual(len(palette), 1)
        self.assertEqual(palette[0]['rgb'], (0, 254, 0))

if __name__ == '__main__':
    unittest.main()
