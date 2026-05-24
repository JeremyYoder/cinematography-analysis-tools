import unittest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch
from pathlib import Path
from PIL import Image
from cinematography_tools.heatmap import ActivationPurger, show_heatmap, save_img, generate_heatmaps

class TestHeatmap(unittest.TestCase):
    def test_activation_purger(self):
        layer = nn.Linear(10, 10)
        purger = ActivationPurger(layer)

        x = torch.randn(1, 10)
        with torch.no_grad():
            out = layer(x)

        self.assertIsNotNone(purger.features)
        self.assertTrue(torch.allclose(purger.features, out.detach().cpu()))

        purger.remove()

    @patch('matplotlib.pyplot.savefig')
    def test_show_heatmap(self, mock_savefig):
        img = Image.new('RGB', (100, 100))
        hm = torch.randn(10, 10)
        path = Path('fake_path')
        ax = MagicMock()

        show_heatmap(img, hm, path, "MS", 0, ax)

        ax.imshow.assert_called()
        mock_savefig.assert_called_once()
        args, kwargs = mock_savefig.call_args
        self.assertEqual(args[0], path / "MS_1_heatmap.png")

    @patch('matplotlib.pyplot.savefig')
    def test_save_img(self, mock_savefig):
        img = Image.new('RGB', (100, 100))
        path = Path('fake_path')
        ax = MagicMock()

        save_img(img, path, "MS", 0, ax)

        ax.imshow.assert_called_once_with(img)
        mock_savefig.assert_called_once()
        args, kwargs = mock_savefig.call_args
        self.assertEqual(args[0], path / "MS_1.png")

if __name__ == '__main__':
    unittest.main()
