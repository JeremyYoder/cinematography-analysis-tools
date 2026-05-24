import unittest
import torch
import pandas as pd
from unittest.mock import MagicMock, patch
from pathlib import Path
from PIL import Image
from cinematography_tools.predict import predict_image, predict_images_batch, predict_batch
from cinematography_tools import SHOT_TYPES

class TestPredict(unittest.TestCase):
    def setUp(self):
        self.mock_model = MagicMock(spec=torch.nn.Module)
        self.mock_param = MagicMock()
        self.mock_param.device = 'cpu'
        self.mock_model.parameters.side_effect = lambda: iter([self.mock_param])

        # Mock logits so softmax gives some predictable output
        # Let's say SHOT_TYPES is ['LS', 'FS', 'MS', 'CS', 'ECS']
        self.mock_logits = torch.tensor([[0.0, 0.0, 10.0, 0.0, 0.0]]) # Very confident in MS (index 2)
        self.mock_model.return_value = self.mock_logits

        # Dummy image
        self.dummy_img = Image.new('RGB', (100, 100))

    def test_predict_image(self):
        result = predict_image(self.mock_model, self.dummy_img)
        self.assertEqual(result["shot_type"], SHOT_TYPES[2])
        self.assertAlmostEqual(result["confidence"], 100.0, places=1)
        self.assertEqual(result["file"], "in-memory")

    def test_predict_images_batch(self):
        self.mock_model.return_value = torch.tensor([[0.0, 0.0, 10.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0, 0.0]])

        results = predict_images_batch(self.mock_model, [self.dummy_img, self.dummy_img])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["shot_type"], SHOT_TYPES[2]) # MS
        self.assertEqual(results[1]["shot_type"], SHOT_TYPES[0]) # LS

    @patch('cinematography_tools.predict.discover_images')
    @patch('cinematography_tools.predict.predict_image')
    def test_predict_batch(self, mock_predict_image, mock_discover_images):
        mock_path = Path('fake_dir')
        mock_file = Path('fake_dir/img1.jpg')
        mock_discover_images.return_value = [mock_file]

        mock_predict_image.return_value = {
            "shot_type": "MS",
            "confidence": 95.0,
            "all_predictions": {},
            "file": str(mock_file)
        }

        df = predict_batch(self.mock_model, mock_path, output_path=None)

        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]['shot-type'], 'MS')
        self.assertEqual(df.iloc[0]['prediction'], 95.0)
        self.assertEqual(df.iloc[0]['shot'], 'img1.jpg')

if __name__ == '__main__':
    unittest.main()
