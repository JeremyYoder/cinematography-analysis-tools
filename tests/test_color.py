import unittest
import numpy as np
from PIL import Image
import tempfile
from pathlib import Path

from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette, extract_palettes_batch


class TestColor(unittest.TestCase):
    def test_rgb_to_lab_and_back(self):
        # Test colors: red, green, blue, white, black
        test_colors = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [0, 0, 0]
        ], dtype=np.uint8)

        lab_colors = rgb_to_lab(test_colors)
        recovered_rgb = lab_to_rgb(lab_colors)

        # Allow for off-by-one differences
        difference = np.abs(test_colors.astype(int) - recovered_rgb.astype(int))
        self.assertTrue(np.all(difference <= 2), f"RGB conversion failed. Max difference: {np.max(difference)}")

    def test_extract_palette(self):
        # Create a synthetic image with 3 distinct regions
        img_array = np.zeros((100, 100, 3), dtype=np.uint8)
        img_array[:50, :] = [255, 0, 0]  # Red half
        img_array[50:80, :] = [0, 255, 0] # Green part
        img_array[80:, :] = [0, 0, 255]   # Blue part

        dummy_img = Image.fromarray(img_array)

        # Extract 3 colors
        palette = extract_palette(dummy_img, n_colors=3, sample_size=1000)

        self.assertEqual(len(palette), 3)

        for color_info in palette:
            self.assertIn("rgb", color_info)
            self.assertIn("lab", color_info)
            self.assertIn("hex", color_info)
            self.assertIn("percentage", color_info)
            self.assertIsInstance(color_info["percentage"], float)

        # The dominant colors should be roughly red, green, and blue.
        # Check that one of the colors has high red component.
        rgb_values = [info["rgb"] for info in palette]
        has_red = any(r > 200 and g < 50 and b < 50 for r, g, b in rgb_values)
        self.assertTrue(has_red, "Red color not extracted from synthetic image")

    def test_extract_palettes_batch(self):
        temp_dir = None
        try:
            temp_dir = tempfile.TemporaryDirectory()
            dir_path = Path(temp_dir.name)

            # Create a dummy image
            img_array = np.zeros((10, 10, 3), dtype=np.uint8)
            img_array[:, :] = [255, 200, 100]
            dummy_img = Image.fromarray(img_array)
            img_path = dir_path / "dummy.png"
            dummy_img.save(img_path)

            results = extract_palettes_batch([img_path], n_colors=1)

            self.assertEqual(len(results), 1)
            result = results[0]

            self.assertIn("file", result)
            self.assertEqual(result["file"], "dummy.png")

            self.assertIn("palette", result)
            palette = result["palette"]
            self.assertEqual(len(palette), 1)

            color_info = palette[0]
            self.assertIn("rgb", color_info)
            self.assertIn("lab", color_info)
            self.assertIn("hex", color_info)
            self.assertIn("percentage", color_info)
        finally:
            if temp_dir is not None:
                temp_dir.cleanup()

if __name__ == '__main__':
    unittest.main()
