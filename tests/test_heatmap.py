import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
import torch

from cinematography_tools.heatmap import generate_heatmaps

class TestHeatmap(unittest.TestCase):
    @patch("cinematography_tools.heatmap.plt.close")
    @patch("cinematography_tools.heatmap.show_heatmap")
    @patch("cinematography_tools.heatmap.save_img")
    @patch("cinematography_tools.heatmap.Image.open")
    @patch("cinematography_tools.transforms.get_inference_transforms")
    @patch("cinematography_tools.model.load_model")
    @patch("cinematography_tools.heatmap.ensure_directory")
    @patch("cinematography_tools.heatmap.discover_images")
    def test_generate_heatmaps(
        self, mock_discover, mock_ensure_dir, mock_load_model, mock_transforms,
        mock_image_open, mock_save_img, mock_show_heatmap, mock_plt_close
    ):
        mock_file1 = Path("fake_dir/img1.jpg")
        mock_discover.return_value = [mock_file1]

        mock_model = MagicMock()
        # Ensure it has a module for the hook (model[0])
        mock_model.__getitem__.return_value = MagicMock()
        mock_model.parameters.return_value = iter([MagicMock(device="cpu")])
        mock_load_model.return_value = (mock_model, None)

        mock_tfms = MagicMock()
        mock_tfms.return_value = torch.zeros(3, 224, 224)
        mock_transforms.return_value = mock_tfms

        mock_img = MagicMock()
        mock_img.convert.return_value = mock_img
        mock_img.resize.return_value = mock_img
        mock_image_open.return_value = mock_img

        # Mock the logits and probabilities
        mock_model.return_value = torch.tensor([[0.1, 0.8, 0.05, 0.03, 0.02]])

        with patch("cinematography_tools.heatmap.ActivationPurger") as MockPurger:
            mock_purger = MockPurger.return_value
            # Provide fake features (1, 2048, H, W)
            mock_purger.features = torch.rand(1, 2048, 7, 7)

            generate_heatmaps(path_img="fake_dir", path_hms="fake_hms", alpha=0.8)

            mock_discover.assert_called_once_with(Path("fake_dir"), recursive=True)
            mock_load_model.assert_called_once()
            mock_ensure_dir.assert_called_once_with(Path("fake_hms"))

            # Verify the image was processed and heatmap was shown
            mock_image_open.assert_called_once_with("fake_dir/img1.jpg")
            mock_save_img.assert_called_once()
            mock_show_heatmap.assert_called_once()
            self.assertEqual(mock_show_heatmap.call_args[1]["alpha"], 0.8)
