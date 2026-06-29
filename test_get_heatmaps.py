import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util
from pathlib import Path

# Load get-heatmaps.py
spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
get_heatmaps = importlib.util.module_from_spec(spec)
sys.modules["get_heatmaps"] = get_heatmaps
spec.loader.exec_module(get_heatmaps)

class TestGetHeatmaps(unittest.TestCase):
    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('sys.argv', ['get-heatmaps.py', '--path_img', '/fake/img/path'])
    def test_main(self, mock_generate_heatmaps):
        get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base=None,
            path_img='/fake/img/path',
            path_hms=None,
            alpha=0.5
        )

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('sys.argv', ['get-heatmaps.py', '--path_img', '/fake/img/path', '--path_hms', '/fake/hms/path', '--path_base', '/fake/base', '--alpha', '0.8'])
    def test_main_with_all_args(self, mock_generate_heatmaps):
        get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base='/fake/base',
            path_img='/fake/img/path',
            path_hms='/fake/hms/path',
            alpha=0.8
        )

class TestHeatmapCore(unittest.TestCase):
    @patch('cinematography_tools.heatmap.discover_images')
    @patch('cinematography_tools.heatmap.ensure_directory')
    @patch('cinematography_tools.heatmap.ActivationPurger')
    @patch('cinematography_tools.heatmap.Image.open')
    @patch('cinematography_tools.heatmap.show_heatmap')
    @patch('cinematography_tools.heatmap.save_img')
    @patch('cinematography_tools.heatmap.plt.subplots')
    def test_generate_heatmaps(self, mock_subplots, mock_save_img, mock_show_heatmap, mock_open, mock_purger, mock_ensure, mock_discover):
        from cinematography_tools.heatmap import generate_heatmaps
        import PIL.Image
        import torch

        mock_discover.return_value = [Path("/fake/img.jpg")]

        mock_model = MagicMock()
        mock_device = torch.device('cpu') # Use actual CPU device
        mock_param = MagicMock()
        mock_param.device = mock_device
        mock_model.parameters.return_value = iter([mock_param])

        mock_logits = MagicMock()
        mock_model.return_value = mock_logits

        mock_fig = MagicMock()
        mock_ax = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)

        # We need a real-ish PIL Image for the transforms to work without mocking too deeply
        mock_img = PIL.Image.new('RGB', (100, 100))
        mock_open.return_value = mock_img

        with patch('cinematography_tools.model.load_model') as mock_load, \
             patch('torch.nn.init.kaiming_uniform_'), \
             patch('cinematography_tools.heatmap.get_inference_transforms', create=True) as mock_tfms, \
             patch('cinematography_tools.heatmap.torch.nn.functional.softmax') as mock_softmax:

             mock_load.return_value = (mock_model, None)

             # Make sure tfms(img).unsqueeze(0).to(device) works by using real tensor
             mock_tfms.return_value = lambda x: torch.zeros((3, 224, 224))

             mock_probs = MagicMock()
             mock_probs.argmax.return_value.item.return_value = 0
             mock_softmax.return_value.squeeze.return_value = mock_probs

             # Mock the hooks so it does not throw
             mock_hook = MagicMock()
             mock_hook.features = MagicMock()
             mock_hook.features.squeeze.return_value.mean.return_value = MagicMock()
             mock_purger.return_value = mock_hook

             generate_heatmaps(path_img="/fake/img")

             mock_discover.assert_called_once()
             mock_load.assert_called_once()
             mock_save_img.assert_called_once()
             mock_show_heatmap.assert_called_once()

if __name__ == '__main__':
    unittest.main()
