import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
from pathlib import Path

class TestPredict(unittest.TestCase):
    @patch('cinematography_tools.transforms.get_inference_transforms', create=True)
    @patch('PIL.Image.open')

    def test_predict_image(self, mock_open, mock_get_tfms):
        from cinematography_tools.predict import predict_image

        mock_model = MagicMock()
        mock_param = MagicMock()
        mock_param.device = 'cpu'
        mock_model.parameters.return_value = iter([mock_param])

        import torch
        import torch
        mock_model.return_value = torch.tensor([[-10.0, -10.0, 10.0, -10.0, -10.0]])

        mock_tfms = MagicMock()
        mock_tfms.return_value.unsqueeze.return_value.to.return_value = 'tensor'
        mock_get_tfms.return_value = mock_tfms

        mock_img = MagicMock()
        mock_open.return_value.convert.return_value = mock_img

        result = predict_image(mock_model, 'test.jpg')

        self.assertEqual(result['shot_type'], 'FS')
        self.assertTrue(result['confidence'] > 99.0)
        self.assertEqual(result['file'], 'test.jpg')
        mock_model.assert_called_once_with('tensor')

    @patch('cinematography_tools.predict.discover_images')
    @patch('cinematography_tools.predict.predict_image')
    @patch('pandas.DataFrame.to_csv')
    @patch('cinematography_tools.predict.ensure_directory')
    def test_predict_batch(self, mock_ensure, mock_to_csv, mock_predict_image, mock_discover):
        from cinematography_tools.predict import predict_batch

        mock_model = MagicMock()
        mock_param = MagicMock()
        mock_param.device = 'cpu'
        mock_model.parameters.return_value = iter([mock_param])

        mock_file1 = MagicMock()
        mock_file1.relative_to.return_value = 'test1.jpg'

        mock_discover.return_value = [mock_file1]

        mock_predict_image.return_value = {
            'shot_type': 'FS',
            'confidence': 100.0
        }

        with patch('cinematography_tools.transforms.get_inference_transforms') as mock_get_tfms:
            mock_get_tfms.return_value = 'tfms'
            df = predict_batch(mock_model, Path('/fake/dir'), output_path=Path('/fake/out/preds.csv'))

        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]['shot-type'], 'FS')
        self.assertEqual(df.iloc[0]['prediction'], 100.0)

        mock_to_csv.assert_called_once_with(Path('/fake/out/preds.csv'), index=False)

if __name__ == '__main__':
    unittest.main()
