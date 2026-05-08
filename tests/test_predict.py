import unittest
from unittest.mock import MagicMock, patch
import torch
import PIL.Image
from pathlib import Path
from cinematography_tools.predict import predict_image, predict_images_batch

class TestPredict(unittest.TestCase):
    def setUp(self):
        self.mock_model = MagicMock(spec=torch.nn.Module)
        self.mock_model.parameters.return_value = iter([MagicMock(device="cpu")])

        # Create a valid minimum PIL Image to avoid PIL parsing errors
        self.img = PIL.Image.new('RGB', (10, 10))

        # Mock the logits and prediction
        # Output shape should match number of SHOT_TYPES (5): ["CS", "ECS", "FS", "LS", "MS"]
        # Setting the 4th index (index 3) to the highest value so that "LS" is the prediction
        self.mock_logits = torch.tensor([[1.0, 1.0, 1.0, 10.0, 1.0]])
        self.mock_model.return_value = self.mock_logits

    @patch('cinematography_tools.predict.Image.open')
    def test_predict_image_optional_args(self, mock_open):
        mock_open.return_value = self.img

        # 1. Test with default (no optional args)
        result1 = predict_image(self.mock_model, self.img)
        self.assertEqual(result1['shot_type'], 'LS')

        # 2. Test with custom device and tfms
        mock_device = torch.device("cpu")
        mock_tfms = MagicMock()

        # We need mock_tfms to return a MagicMock so we can track .unsqueeze().to()
        # because predict_image calls: tfms(img).unsqueeze(0).to(device)
        mock_tensor = MagicMock()
        mock_tfms.return_value = mock_tensor

        result2 = predict_image(self.mock_model, self.img, device=mock_device, tfms=mock_tfms)
        self.assertEqual(result2['shot_type'], 'LS')
        mock_tfms.assert_called_once()
        # Ensure it moved to device
        mock_tensor.unsqueeze.return_value.to.assert_called_with(mock_device)

    def test_predict_images_batch_optional_args(self):
        # 1. Test with default
        results1 = predict_images_batch(self.mock_model, [self.img])
        self.assertEqual(len(results1), 1)
        self.assertEqual(results1[0]['shot_type'], 'LS')

        # 2. Test with custom device and tfms
        mock_device = torch.device("cpu")
        mock_tfms = MagicMock()

        # We need it to return a real tensor here because torch.stack needs real tensors
        mock_tfms.return_value = torch.ones((3, 224, 224))

        with patch('torch.stack') as mock_stack:
            mock_stacked_tensor = MagicMock()
            mock_stack.return_value = mock_stacked_tensor

            results2 = predict_images_batch(self.mock_model, [self.img], device=mock_device, tfms=mock_tfms)

            self.assertEqual(len(results2), 1)
            self.assertEqual(results2[0]['shot_type'], 'LS')
            mock_tfms.assert_called()
            mock_stacked_tensor.to.assert_called_with(mock_device)
        # It's stacked then sent to device, let's verify mock_model was called with tensor
        self.assertTrue(self.mock_model.called)

if __name__ == '__main__':
    unittest.main()
