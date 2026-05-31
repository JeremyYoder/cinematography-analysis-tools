import unittest
import torch
from unittest.mock import patch, MagicMock

class TestTransforms(unittest.TestCase):
    @patch('torchvision.transforms.Compose')
    def test_get_inference_transforms(self, mock_compose):
        from cinematography_tools.transforms import get_inference_transforms

        mock_compose.return_value = "mocked_transforms"

        tfms = get_inference_transforms(224)

        self.assertEqual(tfms, "mocked_transforms")
        mock_compose.assert_called_once()

        # Verify the compose list has Resize, CenterCrop, ToTensor, Normalize
        call_args = mock_compose.call_args[0][0]
        self.assertEqual(len(call_args), 4)

    @patch('torchvision.transforms.RandomErasing')
    def test_xtra_tfms(self, mock_re):
        from cinematography_tools.transforms import xtra_tfms

        tfms = xtra_tfms()
        self.assertEqual(len(tfms), 3)

    @patch('torchvision.transforms.Compose')
    def test_get_tfms(self, mock_compose):
        from cinematography_tools.transforms import get_tfms

        mock_compose.return_value = "mocked_transforms"

        train_tfms, valid_tfms = get_tfms()

        # Compose is called twice: once for train_tfms and once internally in get_inference_transforms
        self.assertEqual(mock_compose.call_count, 2)

if __name__ == "__main__":
    unittest.main()
