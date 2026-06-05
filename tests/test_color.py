import unittest
import numpy as np
from PIL import Image
from pathlib import Path
import tempfile
import os

from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette, extract_palettes_batch

class TestColor(unittest.TestCase):
    def test_rgb_to_lab(self):
        # White
        rgb = np.array([[255, 255, 255]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        self.assertTrue(np.allclose(lab, [[100.0, 0.0, 0.0]], atol=0.1))

        # Black
        rgb = np.array([[0, 0, 0]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        self.assertTrue(np.allclose(lab, [[0.0, 0.0, 0.0]], atol=0.1))

        # Red
        rgb = np.array([[255, 0, 0]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)
        # Expected LAB for pure red in D65
        self.assertTrue(np.allclose(lab, [[53.24, 80.09, 67.20]], atol=0.5))

    def test_lab_to_rgb(self):
        # White
        lab = np.array([[100.0, 0.0, 0.0]])
        rgb = lab_to_rgb(lab)
        self.assertTrue(np.allclose(rgb, [[255, 255, 255]], atol=1))

        # Black
        lab = np.array([[0.0, 0.0, 0.0]])
        rgb = lab_to_rgb(lab)
        self.assertTrue(np.allclose(rgb, [[0, 0, 0]], atol=1))

        # Red
        lab = np.array([[53.24, 80.09, 67.20]])
        rgb = lab_to_rgb(lab)
        self.assertTrue(np.allclose(rgb, [[255, 0, 0]], atol=2))

    def test_rgb_to_lab_and_back(self):
        rgb_original = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [128, 128, 128]
        ], dtype=np.uint8)

        lab = rgb_to_lab(rgb_original)
        rgb_restored = lab_to_rgb(lab)

        self.assertTrue(np.allclose(rgb_original, rgb_restored, atol=2))

    def test_extract_palette(self):
        # Create a simple image with 3 distinct colors
        # 100x100 red, 100x100 green, 100x100 blue
        red = np.zeros((100, 100, 3), dtype=np.uint8)
        red[:] = [255, 0, 0]

        green = np.zeros((100, 100, 3), dtype=np.uint8)
        green[:] = [0, 255, 0]

        blue = np.zeros((100, 100, 3), dtype=np.uint8)
        blue[:] = [0, 0, 255]

        img_arr = np.vstack([red, green, blue])
        img = Image.fromarray(img_arr)

        palette = extract_palette(img, n_colors=3)

        self.assertEqual(len(palette), 3)

        # Check that we got the colors roughly right (rounding errors expected)
        found_red = False
        found_green = False
        found_blue = False

        for color in palette:
            rgb = color['rgb']
            if rgb[0] > 200 and rgb[1] < 50 and rgb[2] < 50:
                found_red = True
            elif rgb[0] < 50 and rgb[1] > 200 and rgb[2] < 50:
                found_green = True
            elif rgb[0] < 50 and rgb[1] < 50 and rgb[2] > 200:
                found_blue = True

            # Percentages should be roughly equal (~33.3%)
            self.assertTrue(30 < color['percentage'] < 35)

        self.assertTrue(found_red)
        self.assertTrue(found_green)
        self.assertTrue(found_blue)

    def test_extract_palettes_batch(self):
        # Create temporary images
        with tempfile.TemporaryDirectory() as tmpdir:
            img1_path = Path(tmpdir) / "test1.jpg"
            img2_path = Path(tmpdir) / "test2.jpg"

            # Solid red
            arr1 = np.zeros((10, 10, 3), dtype=np.uint8)
            arr1[:] = [255, 0, 0]
            img1 = Image.fromarray(arr1)
            img1.save(img1_path)

            # Solid blue
            arr2 = np.zeros((10, 10, 3), dtype=np.uint8)
            arr2[:] = [0, 0, 255]
            img2 = Image.fromarray(arr2)
            img2.save(img2_path)

            results = extract_palettes_batch([img1_path, img2_path], n_colors=1)

            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]['file'], "test1.jpg")
            self.assertEqual(len(results[0]['palette']), 1)

            self.assertEqual(results[1]['file'], "test2.jpg")
            self.assertEqual(len(results[1]['palette']), 1)

            # Check if errors are handled for invalid paths
            results_with_error = extract_palettes_batch([Path(tmpdir) / "nonexistent.jpg"])
            self.assertEqual(len(results_with_error), 1)
            self.assertEqual(results_with_error[0]['file'], "nonexistent.jpg")
            self.assertEqual(results_with_error[0]['palette'], [])
            self.assertIn('error', results_with_error[0])

if __name__ == '__main__':
    unittest.main()
