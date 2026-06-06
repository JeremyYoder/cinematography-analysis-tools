import unittest
import numpy as np
from PIL import Image
import tempfile
from pathlib import Path
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette, extract_palettes_batch

class TestColor(unittest.TestCase):
    def test_rgb_to_lab_and_back(self):
        # Create some basic RGB colors: Red, Green, Blue, White, Black
        rgb_colors = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [0, 0, 0]
        ], dtype=np.uint8)

        # Convert to LAB
        lab_colors = rgb_to_lab(rgb_colors)
        self.assertEqual(lab_colors.shape, (5, 3))

        # Convert back to RGB
        rgb_recovered = lab_to_rgb(lab_colors)
        self.assertEqual(rgb_recovered.shape, (5, 3))

        # Check approximate match (allowing for off-by-one errors)
        self.assertTrue(np.all(np.abs(rgb_colors.astype(int) - rgb_recovered.astype(int)) <= 2))

    def test_extract_palette_numpy(self):
        # Create a synthetic image using numpy: half red, half blue
        img_np = np.zeros((100, 100, 3), dtype=np.uint8)
        img_np[:50, :, :] = [255, 0, 0]
        img_np[50:, :, :] = [0, 0, 255]

        palette = extract_palette(img_np, n_colors=2, sample_size=1000)

        self.assertEqual(len(palette), 2)
        for color_dict in palette:
            self.assertIn("rgb", color_dict)
            self.assertIn("lab", color_dict)
            self.assertIn("hex", color_dict)
            self.assertIn("percentage", color_dict)
            self.assertTrue(0 <= color_dict["percentage"] <= 100)

        # We should find roughly 50% red and 50% blue
        percentages = [c["percentage"] for c in palette]
        self.assertTrue(45 < percentages[0] < 55)
        self.assertTrue(45 < percentages[1] < 55)

    def test_extract_palette_pil(self):
        # Create a synthetic image using PIL
        img = Image.new("RGB", (50, 50), color="green")

        palette = extract_palette(img, n_colors=1)
        self.assertEqual(len(palette), 1)

        c = palette[0]
        # Should be completely green (around 100%)
        self.assertAlmostEqual(c["percentage"], 100.0, delta=1.0)

        r, g, b = c["rgb"]
        # In standard HTML/PIL color names, "green" is often (0, 128, 0)
        self.assertTrue(g >= 120)
        self.assertTrue(r < 5)
        self.assertTrue(b < 5)

    def test_extract_palettes_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            img1_path = tmp_path / "img1.png"
            img2_path = tmp_path / "img2.png"

            # Create synthetic images
            Image.new("RGB", (10, 10), color="blue").save(img1_path)
            Image.new("RGB", (10, 10), color="red").save(img2_path)

            results = extract_palettes_batch([img1_path, img2_path], n_colors=1)

            self.assertEqual(len(results), 2)

            self.assertEqual(results[0]["file"], "img1.png")
            self.assertEqual(len(results[0]["palette"]), 1)

            self.assertEqual(results[1]["file"], "img2.png")
            self.assertEqual(len(results[1]["palette"]), 1)

if __name__ == "__main__":
    unittest.main()
