import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

from cinematography_tools.heatmap import generate_heatmaps

class TestHeatmap(unittest.TestCase):
    @patch('cinematography_tools.heatmap.plt.subplots')
    @patch('cinematography_tools.heatmap.show_heatmap')
    @patch('cinematography_tools.heatmap.save_img')
    @patch('cinematography_tools.heatmap.Image.open')
    @patch('cinematography_tools.model.load_model')
    @patch('cinematography_tools.heatmap.discover_images')
    @patch('cinematography_tools.heatmap.ensure_directory')
    @patch('cinematography_tools.transforms.get_inference_transforms')
    @patch('cinematography_tools.heatmap.ActivationPurger')
    @patch('torch.no_grad')
    def test_generate_heatmaps(self, mock_no_grad, mock_purger, mock_get_tfms, mock_ensure_dir, mock_discover, mock_load_model, mock_open, mock_save_img, mock_show_heatmap, mock_subplots):
        mock_model = MagicMock()
        mock_device = MagicMock()
        mock_model.parameters.return_value = iter([MagicMock(device=mock_device)])
        mock_load_model.return_value = (mock_model, None)

        mock_file1 = Path('test1.jpg')
        mock_file2 = Path('test2.png')
        mock_discover.return_value = [mock_file1, mock_file2]

        mock_img = MagicMock()
        mock_open.return_value = mock_img

        mock_tfms = MagicMock()
        mock_get_tfms.return_value = mock_tfms

        mock_hook = MagicMock()
        mock_hook.features = MagicMock()
        mock_hook.features.squeeze.return_value.mean.return_value = MagicMock()
        mock_purger.return_value = mock_hook

        mock_fig, mock_ax = MagicMock(), MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)

        mock_logits = MagicMock()
        mock_model.return_value = mock_logits
        with patch('torch.nn.functional.softmax') as mock_softmax:
            mock_probs = MagicMock()
            mock_probs.squeeze.return_value.argmax.return_value.item.return_value = 0
            mock_softmax.return_value = mock_probs

            generate_heatmaps(path_base=None, path_img='/fake/img', path_hms='/fake/hms', alpha=0.8)

        mock_discover.assert_called_once()
        self.assertEqual(mock_save_img.call_count, 2)
        self.assertEqual(mock_show_heatmap.call_count, 2)
        mock_hook.remove.assert_called_once()
        mock_subplots.assert_called_once()

if __name__ == '__main__':
    unittest.main()
