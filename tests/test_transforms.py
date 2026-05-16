import unittest
from unittest.mock import patch, MagicMock

class TestTransforms(unittest.TestCase):
    @patch('torchvision.transforms.RandomErasing')
    @patch('torchvision.transforms.RandomPerspective')
    @patch('torchvision.transforms.RandomAffine')
    def test_xtra_tfms(self, mock_affine, mock_perspective, mock_erasing):
        from cinematography_tools.transforms import xtra_tfms

        mock_erasing.return_value = 'erasing'
        mock_perspective.return_value = 'perspective'
        mock_affine.return_value = 'affine'

        tfms = xtra_tfms(base_size=400)

        self.assertEqual(len(tfms), 3)
        self.assertEqual(tfms, ['erasing', 'perspective', 'affine'])

        mock_erasing.assert_called_once_with(p=0.8, scale=(0.02, 0.33), value='random')
        mock_perspective.assert_called_once_with(distortion_scale=0.2, p=0.5)
        mock_affine.assert_called_once_with(degrees=5, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5)

    @patch('torchvision.transforms.Compose')
    def test_get_inference_transforms(self, mock_compose):
        from cinematography_tools.transforms import get_inference_transforms
        mock_compose.return_value = 'compose'

        tfm = get_inference_transforms(size=224)

        self.assertEqual(tfm, 'compose')
        mock_compose.assert_called_once()

if __name__ == '__main__':
    unittest.main()
