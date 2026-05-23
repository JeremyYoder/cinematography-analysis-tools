import unittest
import torch
import pandas as pd
from pathlib import Path
import tempfile
import shutil
from PIL import Image
import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath('src'))

from cinematography_tools.predict import predict_image, predict_images_batch, predict_batch

class TestPredict(unittest.TestCase):
    def setUp(self):
        self.mock_model = MagicMock(spec=torch.nn.Module)

        # We need device to be setup correctly each time
        def get_device(*args, **kwargs):
            mock_param = MagicMock()
            mock_param.device = 'cpu'
            return iter([mock_param])

        self.mock_model.parameters.side_effect = get_device
        # SHOT_TYPES = ["CS", "ECS", "FS", "LS", "MS"]
        # Make CS highest (index 0)
        self.mock_model.return_value = torch.tensor([[10.0, 0.1, 0.1, 0.1, 0.1]])

    def test_predict_image(self):
        img = Image.new('RGB', (100, 100))
        result = predict_image(self.mock_model, img)
        self.assertIn("shot_type", result)
        self.assertEqual(result["shot_type"], "CS")
        self.assertIn("confidence", result)
        self.assertIn("all_predictions", result)

    def test_predict_images_batch(self):
        imgs = [Image.new('RGB', (100, 100)) for _ in range(3)]
        self.mock_model.return_value = torch.tensor([
            [0.1, 0.1, 0.1, 10.0, 0.1], # LS (index 3)
            [0.1, 0.1, 10.0, 0.1, 0.1], # FS (index 2)
            [0.1, 10.0, 0.1, 0.1, 0.1]  # ECS (index 1)
        ])
        results = predict_images_batch(self.mock_model, imgs)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["shot_type"], "LS")
        self.assertEqual(results[1]["shot_type"], "FS")
        self.assertEqual(results[2]["shot_type"], "ECS")

    @patch('cinematography_tools.predict.predict_image')
    @patch('cinematography_tools.predict.discover_images')
    def test_predict_batch(self, mock_discover, mock_predict_image):
        mock_discover.return_value = [Path("dummy_dir/test1.jpg"), Path("dummy_dir/test2.jpg")]
        mock_predict_image.side_effect = [
            {"shot_type": "LS", "confidence": 95.0, "file": "dummy_dir/test1.jpg"},
            {"shot_type": "MS", "confidence": 85.0, "file": "dummy_dir/test2.jpg"}
        ]

        df = predict_batch(self.mock_model, Path("dummy_dir"))
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]["shot-type"], "LS")
        self.assertEqual(df.iloc[1]["shot-type"], "MS")

if __name__ == '__main__':
    unittest.main()
