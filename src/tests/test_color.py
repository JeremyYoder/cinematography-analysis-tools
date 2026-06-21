import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import extract_palette, rgb_to_lab, lab_to_rgb

class TestColor(unittest.TestCase):
    def test_extract_palette_thumbnail_speedup(self):
        img_array = np.random.randint(0, 255, (2000, 2000, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        palette = extract_palette(img)
        self.assertGreater(len(palette), 0)

    def test_color_space_conversion_reversibility(self):
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        rgb_reconstructed = lab_to_rgb(lab)

        # Check off-by-one difference due to float rounding as specified in memory
        diff = np.abs(rgb.astype(np.int16) - rgb_reconstructed.astype(np.int16))
        self.assertTrue(np.all(diff <= 1))

if __name__ == '__main__':
    unittest.main()
