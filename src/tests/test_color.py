import unittest
import numpy as np
from PIL import Image
from pathlib import Path
import tempfile

from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette, extract_palettes_batch

class TestColor(unittest.TestCase):
    def test_rgb_to_lab_reversibility(self):
        # Test basic colors
        colors_rgb = np.array([
            [255, 0, 0],     # Red
            [0, 255, 0],     # Lime
            [0, 0, 255],     # Blue
            [255, 255, 255], # White
            [0, 0, 0],       # Black
        ], dtype=np.uint8)

        lab = rgb_to_lab(colors_rgb)
        recovered_rgb = lab_to_rgb(lab)

        # Expect small off-by-one differences
        diff = np.abs(colors_rgb.astype(np.int32) - recovered_rgb.astype(np.int32))
        self.assertTrue(np.all(diff <= 2), f"Difference too large: {diff}")

    def test_extract_palette(self):
        # Create a synthetic image
        img_arr = np.zeros((100, 100, 3), dtype=np.uint8)
        img_arr[:50, :] = [255, 0, 0] # Red top half
        img_arr[50:, :] = [0, 255, 0] # Lime bottom half
        img = Image.fromarray(img_arr)

        palette = extract_palette(img, n_colors=2, sample_size=100)

        self.assertEqual(len(palette), 2)
        # Check that we found red and lime
        # The exact order might vary, but both should be roughly 50%
        for color in palette:
            self.assertTrue(40 <= color["percentage"] <= 60)
            rgb = color["rgb"]
            diff_red = np.abs(np.array(rgb) - np.array([255, 0, 0]))
            diff_lime = np.abs(np.array(rgb) - np.array([0, 255, 0]))
            self.assertTrue(np.all(diff_red <= 2) or np.all(diff_lime <= 2))

    def test_extract_palettes_batch(self):
        # Create temporary images
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            img1_path = tmpdir_path / "img1.png"
            img2_path = tmpdir_path / "img2.png"

            img_arr1 = np.zeros((50, 50, 3), dtype=np.uint8)
            img_arr1[:] = [255, 0, 0]
            Image.fromarray(img_arr1).save(img1_path)

            img_arr2 = np.zeros((50, 50, 3), dtype=np.uint8)
            img_arr2[:] = [0, 0, 255]
            Image.fromarray(img_arr2).save(img2_path)

            results = extract_palettes_batch([img1_path, img2_path], n_colors=1)

            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]["file"], "img1.png")
            self.assertEqual(results[1]["file"], "img2.png")
            self.assertTrue(len(results[0]["palette"]) > 0)
            self.assertTrue(len(results[1]["palette"]) > 0)

if __name__ == '__main__':
    unittest.main()
