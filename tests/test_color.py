import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from cinematography_tools.color import (
    extract_palette,
    extract_palettes_batch,
    lab_to_rgb,
    rgb_to_lab,
)


class TestColor(unittest.TestCase):
    def test_rgb_to_lab_and_back(self):
        # Test extreme and mid values
        rgb_input = np.array([
            [0, 0, 0],       # Black
            [255, 255, 255], # White
            [255, 0, 0],     # Red
            [0, 255, 0],     # Green
            [0, 0, 255],     # Blue
            [128, 128, 128], # Gray
        ], dtype=np.uint8)

        lab = rgb_to_lab(rgb_input)

        # Check shape
        self.assertEqual(lab.shape, rgb_input.shape)

        rgb_output = lab_to_rgb(lab)

        # Check roundtrip (allow small tolerance due to quantization and precision)
        np.testing.assert_allclose(rgb_output, rgb_input, atol=2)

    def test_extract_palette_numpy(self):
        # Create a simple image with 3 distinct colors
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:50, :] = [255, 0, 0] # Red (50%)
        img[50:80, :] = [0, 255, 0] # Green (30%)
        img[80:, :] = [0, 0, 255] # Blue (20%)

        palette = extract_palette(img, n_colors=3, sample_size=1000)

        self.assertEqual(len(palette), 3)
        # Dominant should be roughly red
        np.testing.assert_allclose(palette[0]['rgb'], (255, 0, 0), atol=2)
        self.assertAlmostEqual(palette[0]['percentage'], 50.0, delta=5.0)

        # Second should be roughly green
        np.testing.assert_allclose(palette[1]['rgb'], (0, 255, 0), atol=2)
        self.assertAlmostEqual(palette[1]['percentage'], 30.0, delta=5.0)

        # Third should be roughly blue
        np.testing.assert_allclose(palette[2]['rgb'], (0, 0, 255), atol=2)
        self.assertAlmostEqual(palette[2]['percentage'], 20.0, delta=5.0)

    def test_extract_palette_pil(self):
        # Create a simple PIL image
        img_arr = np.zeros((10, 10, 3), dtype=np.uint8)
        img_arr[:] = [128, 128, 128] # All gray
        pil_img = Image.fromarray(img_arr)

        palette = extract_palette(pil_img, n_colors=1)
        self.assertEqual(len(palette), 1)
        np.testing.assert_allclose(palette[0]['rgb'], (128, 128, 128), atol=2)
        self.assertEqual(palette[0]['percentage'], 100.0)

    @patch('cinematography_tools.color.Image.open')
    def test_extract_palette_path(self, mock_open):
        mock_img = MagicMock()
        img_arr = np.zeros((10, 10, 3), dtype=np.uint8)
        img_arr[:] = [128, 128, 128] # All gray
        mock_img.convert.return_value = Image.fromarray(img_arr)
        mock_open.return_value = mock_img

        palette = extract_palette('dummy_path.jpg', n_colors=1)
        self.assertEqual(len(palette), 1)
        np.testing.assert_allclose(palette[0]['rgb'], (128, 128, 128), atol=2)
        mock_open.assert_called_once_with('dummy_path.jpg')

    @patch('cinematography_tools.color.extract_palette')
    def test_extract_palettes_batch(self, mock_extract):
        mock_extract.side_effect = [
            [{'rgb': (255, 0, 0)}],
            Exception("Simulated extraction error")
        ]

        paths = [Path("test1.jpg"), Path("test2.jpg")]

        results = extract_palettes_batch(paths, n_colors=1)

        self.assertEqual(len(results), 2)

        self.assertEqual(results[0]['file'], "test1.jpg")
        self.assertEqual(results[0]['palette'], [{'rgb': (255, 0, 0)}])

        self.assertEqual(results[1]['file'], "test2.jpg")
        self.assertEqual(results[1]['palette'], [])
        self.assertEqual(results[1]['error'], "Simulated extraction error")


if __name__ == '__main__':
    unittest.main()
