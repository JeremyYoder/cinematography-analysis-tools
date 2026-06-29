import sys
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
from pathlib import Path
import importlib.util

# Load get-preds.py
spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
get_preds = importlib.util.module_from_spec(spec)
sys.modules["get_preds"] = get_preds
spec.loader.exec_module(get_preds)

class TestGetPreds(unittest.TestCase):
    @patch('cinematography_tools.predict.run_predictions')
    @patch('sys.argv', ['get-preds.py', '--path_img', '/fake/img/path'])
    def test_main(self, mock_run_predictions):
        get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base=None,
            path_img='/fake/img/path',
            path_preds=None
        )

    @patch('cinematography_tools.predict.run_predictions')
    @patch('sys.argv', ['get-preds.py', '--path_img', '/fake/img/path', '--path_preds', '/fake/preds/path', '--path_base', '/fake/base'])
    def test_main_with_all_args(self, mock_run_predictions):
        get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base='/fake/base',
            path_img='/fake/img/path',
            path_preds='/fake/preds/path'
        )

class TestPredictCore(unittest.TestCase):
    @patch('cinematography_tools.predict.predict_image')
    @patch('cinematography_tools.predict.discover_images')
    def test_predict_batch(self, mock_discover, mock_predict_image):
        from cinematography_tools.predict import predict_batch

        mock_model = MagicMock()
        mock_dir = Path("/fake/dir")

        mock_file1 = mock_dir / "img1.jpg"
        mock_discover.return_value = [mock_file1]

        mock_predict_image.return_value = {
            "shot_type": "MS",
            "confidence": 95.0,
            "file": str(mock_file1)
        }

        df = predict_batch(mock_model, mock_dir, output_path=None)

        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["shot-type"], "MS")
        self.assertEqual(df.iloc[0]["prediction"], 95.0)

if __name__ == '__main__':
    unittest.main()
