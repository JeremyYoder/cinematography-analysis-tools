import unittest
import torch
import numpy as np
from unittest.mock import MagicMock, patch
from cinematography_tools.heatmap import ActivationPurger, show_heatmap, save_img, generate_heatmaps

class TestHeatmap(unittest.TestCase):
    @patch('cinematography_tools.heatmap.plt')
    def test_show_heatmap(self, mock_plt):
        img = MagicMock()
        hm = torch.zeros(10, 10)
        path = MagicMock()

        mock_ax = MagicMock()
        show_heatmap(img, hm, path, "LS", 0, mock_ax)

        mock_ax.imshow.assert_called()
        mock_plt.savefig.assert_called()

    @patch('cinematography_tools.heatmap.plt')
    def test_save_img(self, mock_plt):
        img = MagicMock()
        path = MagicMock()

        mock_ax = MagicMock()
        save_img(img, path, "LS", 0, mock_ax)

        mock_ax.imshow.assert_called()
        mock_plt.savefig.assert_called()

    def test_activation_purger(self):
        mock_layer = MagicMock()
        purger = ActivationPurger(mock_layer)
        mock_layer.register_forward_hook.assert_called()

        # Test hook
        mock_output = torch.zeros(1, 10, 10)
        purger.hook_fn(None, None, mock_output)
        self.assertIsNotNone(purger.features)

        purger.remove()
        purger.hook.remove.assert_called()

if __name__ == '__main__':
    unittest.main()
