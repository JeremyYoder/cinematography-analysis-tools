import unittest
import numpy as np
from PIL import Image
from unittest.mock import patch
from cinematography_tools.color import extract_palette

class TestColor(unittest.TestCase):
    def test_extract_palette_downsampling(self):
        # Create a large dummy image to trigger downsampling
        img = Image.fromarray(np.random.randint(0, 255, (2000, 2000, 3), dtype=np.uint8))
        palette = extract_palette(img, n_colors=2, sample_size=1000)
        self.assertEqual(len(palette), 2)
        for p in palette:
            self.assertIn("rgb", p)
            self.assertIn("lab", p)
            self.assertIn("hex", p)
            self.assertIn("percentage", p)

if __name__ == '__main__':
    unittest.main()
