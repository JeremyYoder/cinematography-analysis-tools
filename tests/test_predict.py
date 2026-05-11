import unittest
import torch
import numpy as np
from PIL import Image
from unittest.mock import MagicMock, patch
from cinematography_tools.predict import predict_image, predict_images_batch

class TestPredict(unittest.TestCase):
    @patch('cinematography_tools.transforms.get_inference_transforms')
    def test_predict_image(self, mock_tfms):
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([MagicMock(device=torch.device('cpu'))])
        mock_tfms.return_value = lambda x: torch.zeros(3, 224, 224)
        mock_model.return_value = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])

        img = Image.new('RGB', (10, 10))
        result = predict_image(mock_model, img)
        self.assertIn('shot_type', result)
        self.assertIn('confidence', result)

    @patch('cinematography_tools.transforms.get_inference_transforms')
    def test_predict_images_batch(self, mock_tfms):
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([MagicMock(device=torch.device('cpu'))])
        mock_tfms.return_value = lambda x: torch.zeros(3, 224, 224)
        mock_model.return_value = torch.tensor([
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0]
        ])

        imgs = [Image.new('RGB', (10, 10)), Image.new('RGB', (10, 10))]
        results = predict_images_batch(mock_model, imgs)
        self.assertEqual(len(results), 2)
        self.assertIn('shot_type', results[0])

if __name__ == '__main__':
    unittest.main()
