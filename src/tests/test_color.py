import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette

class TestColorConversions(unittest.TestCase):
    def test_rgb_to_lab_and_back(self):
        # Pure red, green (lime), blue, white, black
        rgb_colors = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [0, 0, 0]
        ], dtype=np.uint8)

        lab_colors = rgb_to_lab(rgb_colors)

        # Check shape
        self.assertEqual(lab_colors.shape, rgb_colors.shape)

        # Convert back
        recovered_rgb = lab_to_rgb(lab_colors)

        # Allow for small rounding differences (+/- 1)
        diff = np.abs(rgb_colors.astype(int) - recovered_rgb.astype(int))
        self.assertTrue(np.all(diff <= 1), f"Conversion error: {diff}")

    def test_extract_palette(self):
        # Create a synthetic image: half red, half green (lime)
        img = Image.new("RGB", (100, 100), color="lime")

        # We need to make it half red. Let's convert to numpy array to modify
        arr = np.array(img)
        # Using slice assignment to maintain correct data type as per memory
        arr[:50, :, :] = [255, 0, 0]

        img_modified = Image.fromarray(arr)

        # Extract palette, asking for 2 colors
        palette = extract_palette(img_modified, n_colors=2, sample_size=1000)

        self.assertEqual(len(palette), 2)

        # Sort palette by percentage descending
        palette = sorted(palette, key=lambda x: x["percentage"], reverse=True)

        # Because it's exactly 50/50, order might vary, but both should be ~50%.
        # Subsampling random elements out of 10000 into 1000 can cause it to be slightly off.
        self.assertAlmostEqual(palette[0]["percentage"], 50.0, delta=10.0)
        self.assertAlmostEqual(palette[1]["percentage"], 50.0, delta=10.0)

        # Check that one is red and one is green
        colors_extracted = [p["rgb"] for p in palette]

        # approximate matching for red
        red_found = any(abs(c[0]-255) <= 1 and abs(c[1]-0) <= 1 and abs(c[2]-0) <= 1 for c in colors_extracted)
        # approximate matching for green (lime)
        green_found = any(abs(c[0]-0) <= 1 and abs(c[1]-255) <= 1 and abs(c[2]-0) <= 1 for c in colors_extracted)

        self.assertTrue(red_found, f"Red not found in palette: {colors_extracted}")
        self.assertTrue(green_found, f"Green not found in palette: {colors_extracted}")

if __name__ == '__main__':
    unittest.main()
