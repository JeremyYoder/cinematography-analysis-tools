import unittest
from unittest.mock import MagicMock, patch
from PIL import Image
import torch
import sys

class TestPredict(unittest.TestCase):
    @patch('cinematography_tools.transforms.get_inference_transforms')
    @patch('torch.stack')
    @patch('torch.no_grad')
    @patch('torch.nn.functional.softmax')
    def test_predict_images_batch(self, mock_softmax, mock_no_grad, mock_stack, mock_get_tfms):
        from cinematography_tools.predict import predict_images_batch, SHOT_TYPES
        # SHOT_TYPES = ["CS", "ECS", "FS", "LS", "MS"]
        # To get CS as highest, index 0 should be highest.
        # To get LS as highest, index 3 should be highest.

        # Setup mock model
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([MagicMock(device='cpu')])

        # Setup transforms
        mock_tfm = MagicMock()
        mock_get_tfms.return_value = mock_tfm
        mock_tfm.return_value = MagicMock() # mock tensor

        mock_stack.return_value = MagicMock(to=MagicMock(return_value=MagicMock()))

        import numpy as np
        mock_probs = MagicMock()
        mock_probs.cpu.return_value.numpy.return_value = np.array([
            [0.6, 0.1, 0.1, 0.1, 0.1], # Index 0 (CS) is highest
            [0.05, 0.05, 0.05, 0.8, 0.05] # Index 3 (LS) is highest
        ])

        mock_softmax.return_value = mock_probs

        img1 = Image.new("RGB", (100, 100))
        img2 = Image.new("RGB", (100, 100))

        results = predict_images_batch(mock_model, [img1, img2])

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["shot_type"], "CS")
        self.assertEqual(results[1]["shot_type"], "LS")
        self.assertAlmostEqual(results[0]["confidence"], 60.0)
        self.assertAlmostEqual(results[1]["confidence"], 80.0)

if __name__ == '__main__':
    unittest.main()
