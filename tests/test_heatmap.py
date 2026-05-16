import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

class TestHeatmap(unittest.TestCase):
    @patch('cinematography_tools.heatmap.plt')
    @patch('cinematography_tools.heatmap.ActivationPurger')
    @patch('cinematography_tools.model.load_model', create=True)
    @patch('cinematography_tools.heatmap.discover_images')
    @patch('cinematography_tools.heatmap.ensure_directory')
    @patch('PIL.Image.open')

    @patch('cinematography_tools.heatmap.save_img')
    @patch('cinematography_tools.heatmap.show_heatmap')
    @patch('cinematography_tools.transforms.get_inference_transforms')
    def test_generate_heatmaps(self, mock_get_tfms, mock_show_heatmap, mock_save_img, mock_open, mock_ensure, mock_discover, mock_load, mock_purger, mock_plt):
        from cinematography_tools.heatmap import generate_heatmaps

        mock_file1 = Path('/fake/img1.jpg')
        mock_file2 = Path('/fake/img2.png')
        mock_discover.return_value = [mock_file1, mock_file2]

        mock_model = MagicMock()
        mock_param = MagicMock()
        mock_param.device = 'cpu'
        mock_model.parameters.return_value = iter([mock_param])

        mock_layer = MagicMock()
        mock_model.__getitem__.return_value = mock_layer

        mock_load.return_value = (mock_model, None)

        mock_fig = MagicMock()
        mock_ax = MagicMock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)

        mock_img = MagicMock()
        mock_open.return_value.convert.return_value = mock_img

        import torch
        mock_model.return_value = torch.tensor([[0.1, 0.2, 0.5, 0.15, 0.05]])


        mock_hook_instance = MagicMock()
        mock_acts = torch.rand(1, 2048, 10, 10)
        mock_hook_instance.features = mock_acts
        mock_purger.return_value = mock_hook_instance

        generate_heatmaps(path_img='/fake/base', path_hms='/fake/hms')

        self.assertEqual(mock_save_img.call_count, 2)
        self.assertEqual(mock_show_heatmap.call_count, 2)
        mock_plt.close.assert_called_once_with(mock_fig)
        mock_ensure.assert_called_once_with(Path('/fake/hms'))

if __name__ == '__main__':
    unittest.main()
