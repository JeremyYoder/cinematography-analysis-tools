import unittest
import torch
import numpy as np
from PIL import Image
from unittest.mock import MagicMock, patch
from cinematography_tools.predict import predict_image, predict_images_batch

class TestPredict(unittest.TestCase):
    def setUp(self):
        # Create a mock model
        self.mock_model = MagicMock(spec=torch.nn.Module)

        # Mock the parameters() method to return a dummy parameter with 'cpu' device
        mock_param = MagicMock()
        mock_param.device = torch.device('cpu')

        # Must return a fresh iterator on each call
        self.mock_model.parameters.side_effect = lambda: iter([mock_param])

        # Create a dummy image
        self.dummy_img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))

    @patch('cinematography_tools.predict.get_inference_transforms', create=True)
    def test_predict_image(self, mock_get_tfms):
        # Mock transforms
        mock_tfms = MagicMock()
        mock_tfms.return_value = torch.zeros(3, 224, 224)
        mock_get_tfms.return_value = mock_tfms

        # Mock model output: index 4=MS is highest
        logits = torch.tensor([[-1.0, -1.0, -1.0, -1.0, 5.0]])
        self.mock_model.return_value = logits

        result = predict_image(self.mock_model, self.dummy_img)

        self.assertEqual(result["shot_type"], "MS")
        self.assertTrue(result["confidence"] > 90.0)

    @patch('cinematography_tools.predict.get_inference_transforms', create=True)
    def test_predict_images_batch(self, mock_get_tfms):
        mock_tfms = MagicMock()
        mock_tfms.return_value = torch.zeros(3, 224, 224)
        mock_get_tfms.return_value = mock_tfms

        # Mock model output for a batch of 2
        logits = torch.tensor([
            [-1.0, -1.0, 5.0, -1.0, -1.0], # Index 2 -> FS
            [5.0, -1.0, -1.0, -1.0, -1.0], # Index 0 -> CS
        ])
        self.mock_model.return_value = logits

        results = predict_images_batch(self.mock_model, [self.dummy_img, self.dummy_img])

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["shot_type"], "FS")
        self.assertEqual(results[1]["shot_type"], "CS")

if __name__ == "__main__":
    unittest.main()
