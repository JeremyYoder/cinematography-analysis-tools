import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
import pandas as pd

from cinematography_tools.predict import run_predictions, predict_batch, predict_image

class TestPredict(unittest.TestCase):
    @patch('cinematography_tools.predict.predict_image')
    @patch('cinematography_tools.predict.discover_images')
    @patch('pandas.DataFrame.to_csv')
    @patch('cinematography_tools.predict.ensure_directory')
    @patch('cinematography_tools.model.load_model')
    def test_run_predictions(self, mock_load_model, mock_ensure_dir, mock_to_csv, mock_discover, mock_predict_image):
        mock_model = MagicMock()
        mock_load_model.return_value = (mock_model, None)

        mock_file1 = Path('/fake/img/test1.jpg')
        mock_file2 = Path('/fake/img/test2.png')
        mock_discover.return_value = [mock_file1, mock_file2]

        mock_predict_image.side_effect = [
            {"shot_type": "LS", "confidence": 95.0, "file": "/fake/img/test1.jpg"},
            {"shot_type": "FS", "confidence": 85.0, "file": "/fake/img/test2.png"}
        ]

        df = run_predictions(path_base=None, path_img='/fake/img', path_preds=None)

        mock_discover.assert_called_once_with(Path('/fake/img'), recursive=True)
        self.assertEqual(mock_predict_image.call_count, 2)
        mock_to_csv.assert_called_once()
        args, kwargs = mock_to_csv.call_args
        self.assertEqual(args[0], Path('/fake/img/preds.csv'))
        self.assertEqual(kwargs.get('index'), False)

    @patch('cinematography_tools.predict.predict_image')
    @patch('cinematography_tools.predict.discover_images')
    @patch('pandas.DataFrame.to_csv')
    @patch('cinematography_tools.predict.ensure_directory')
    @patch('cinematography_tools.model.load_model')
    def test_run_predictions_with_path_preds(self, mock_load_model, mock_ensure_dir, mock_to_csv, mock_discover, mock_predict_image):
        mock_model = MagicMock()
        mock_load_model.return_value = (mock_model, None)

        mock_file1 = Path('/fake/img/test1.jpg')
        mock_discover.return_value = [mock_file1]

        mock_predict_image.return_value = {"shot_type": "LS", "confidence": 95.0, "file": "/fake/img/test1.jpg"}

        df = run_predictions(path_base=None, path_img='/fake/img', path_preds='/fake/preds')

        mock_to_csv.assert_called_once()
        args, kwargs = mock_to_csv.call_args
        self.assertEqual(args[0], Path('/fake/preds/preds.csv'))

if __name__ == '__main__':
    unittest.main()
