import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColor(unittest.TestCase):
    def test_rgb_to_lab(self):
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]])
        lab = rgb_to_lab(rgb)

        # approximate L for pure red, green, blue
        self.assertTrue(np.allclose(lab[0, 0], 53.24, atol=1))
        self.assertTrue(np.allclose(lab[1, 0], 87.73, atol=1))
        self.assertTrue(np.allclose(lab[2, 0], 32.28, atol=1))

    def test_conversion_reversibility(self):
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]])
        lab = rgb_to_lab(rgb)
        rgb_reconstructed = lab_to_rgb(lab)

        # expect small differences due to rounding, so not strict equality
        self.assertTrue(np.allclose(rgb, rgb_reconstructed, atol=2))

    def test_extract_palette(self):
        # generate a test image with dominant red
        img = Image.new('RGB', (100, 100), color='red')

        palette = extract_palette(img, n_colors=1)
        self.assertEqual(len(palette), 1)

        rgb = palette[0]['rgb']
        # 'red' might not be perfectly 255,0,0 depending on kmeans and cluster center
        self.assertTrue(np.allclose(rgb, [255, 0, 0], atol=5))
