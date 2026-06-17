import unittest
import numpy as np
from PIL import Image
from cinematography_tools.color import rgb_to_lab, lab_to_rgb, extract_palette, extract_palettes_batch

class TestColor(unittest.TestCase):
    def test_rgb_to_lab_black_and_white(self):
        rgb = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)
        lab = rgb_to_lab(rgb)

        # Black should be near 0,0,0
        self.assertAlmostEqual(lab[0, 0], 0, places=1)
        self.assertAlmostEqual(lab[0, 1], 0, places=1)
        self.assertAlmostEqual(lab[0, 2], 0, places=1)

        # White should be near 100,0,0
        self.assertAlmostEqual(lab[1, 0], 100, places=1)
        self.assertAlmostEqual(lab[1, 1], 0, places=1)
        self.assertAlmostEqual(lab[1, 2], 0, places=1)

    def test_lab_to_rgb_reversibility(self):
        # Generate some random RGB values
        np.random.seed(42)
        rgb_original = np.random.randint(0, 256, size=(10, 3), dtype=np.uint8)

        # Convert to LAB and back
        lab = rgb_to_lab(rgb_original)
        rgb_reconstructed = lab_to_rgb(lab)

        # Should be very close to original, though some small rounding differences might occur
        diff = np.abs(rgb_original.astype(int) - rgb_reconstructed.astype(int))
        self.assertTrue(np.all(diff <= 2), f"Max difference was {np.max(diff)}")

    def test_extract_palette_synthetic_image(self):
        # Create a 10x10 synthetic image: 80 pixels red, 20 pixels blue
        arr = np.zeros((10, 10, 3), dtype=np.uint8)
        arr[:8, :, :] = [255, 0, 0]  # Red
        arr[8:, :, :] = [0, 0, 255]  # Blue
        img = Image.fromarray(arr)

        # Extract 2 dominant colors
        palette = extract_palette(img, n_colors=2, sample_size=100)

        self.assertEqual(len(palette), 2)

        # First color should be red (most dominant)
        most_dominant = palette[0]
        # Allow small precision errors due to color conversions
        self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(most_dominant['rgb'], (255, 0, 0))))
        self.assertGreater(most_dominant['percentage'], 70)

        # Second color should be blue
        second_dominant = palette[1]
        self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(second_dominant['rgb'], (0, 0, 255))))
        self.assertLess(second_dominant['percentage'], 30)

    def test_extract_palettes_batch(self):
        import tempfile
        from pathlib import Path

        # Create temporary images
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            img1_path = tmpdir_path / "img1.png"
            img2_path = tmpdir_path / "img2.png"

            arr1 = np.zeros((5, 5, 3), dtype=np.uint8)
            arr1[:] = [255, 0, 0]
            Image.fromarray(arr1).save(img1_path)

            arr2 = np.zeros((5, 5, 3), dtype=np.uint8)
            arr2[:] = [0, 255, 0] # Lime
            Image.fromarray(arr2).save(img2_path)

            results = extract_palettes_batch([img1_path, img2_path], n_colors=1)

            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]['file'], "img1.png")
            self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(results[0]['palette'][0]['rgb'], (255, 0, 0))))

            self.assertEqual(results[1]['file'], "img2.png")
            self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(results[1]['palette'][0]['rgb'], (0, 255, 0))))

if __name__ == '__main__':
    unittest.main()
