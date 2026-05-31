import unittest
import torch
import numpy as np
from PIL import Image
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
from cinematography_tools.heatmap import ActivationPurger, generate_heatmaps

class TestHeatmap(unittest.TestCase):
    def test_activation_purger(self):
        # Create a dummy layer
        layer = torch.nn.Conv2d(3, 10, kernel_size=3)

        # Attach hook
        purger = ActivationPurger(layer)

        # Pass dummy data
        x = torch.randn(1, 3, 10, 10)
        y = layer(x)

        # Verify hook captured features
        self.assertIsNotNone(purger.features)
        self.assertEqual(purger.features.shape, y.shape)

        # Test removal
        purger.remove()

    def test_generate_heatmaps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            img_path = tmp_path / "test.jpg"

            # Create a dummy image
            Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(img_path)

            # Mock transforms
            mock_tfms = MagicMock()
            mock_tfms.return_value = torch.zeros(3, 224, 224)

            # Mock model
            mock_model = torch.nn.Sequential(
                torch.nn.Conv2d(3, 10, kernel_size=3),
                torch.nn.AdaptiveAvgPool2d((1, 1)),
                torch.nn.Flatten(),
                torch.nn.Linear(10, 5)
            )

            # To fix the load_model import
            with patch('cinematography_tools.heatmap.discover_images') as mock_discover, \
                 patch('cinematography_tools.heatmap.plt') as mock_plt, \
                 patch('cinematography_tools.heatmap.ActivationPurger') as mock_purger_class, \
                 patch('cinematography_tools.heatmap.show_heatmap'), \
                 patch('cinematography_tools.heatmap.save_img'), \
                 patch('cinematography_tools.model.load_model') as mock_load_model:

                 mock_discover.return_value = [img_path]
                 mock_plt.subplots.return_value = (MagicMock(), MagicMock())

                 mock_purger_instance = MagicMock()
                 mock_purger_instance.features = torch.randn(1, 10, 5, 5)
                 mock_purger_class.return_value = mock_purger_instance

                 mock_load_model.return_value = (mock_model, None)

                 # The function imports load_model locally from .model and get_inference_transforms from .transforms
                 with patch('cinematography_tools.heatmap.get_inference_transforms', create=True) as mock_get_tfms:
                      mock_get_tfms.return_value = mock_tfms

                      # Patch the actual imported load_model in heatmap.py
                      with patch('cinematography_tools.heatmap.load_model', mock_load_model, create=True):
                          generate_heatmaps(path_img=str(tmp_path), path_hms=str(tmp_path))

            mock_plt.subplots.assert_called()

if __name__ == "__main__":
    unittest.main()
