import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
import pandas as pd

from cinematography_tools.predict import predict_batch

class TestPredict(unittest.TestCase):
    @patch("cinematography_tools.predict.predict_image")
    @patch("cinematography_tools.predict.discover_images")
    @patch("pandas.DataFrame.to_csv")
    def test_predict_batch(self, mock_to_csv, mock_discover, mock_predict_image):
        mock_model = MagicMock()
        mock_file1 = Path("fake_dir/img1.jpg")
        mock_file2 = Path("fake_dir/img2.png")

        mock_discover.return_value = [mock_file1, mock_file2]

        mock_predict_image.side_effect = [
            {"shot_type": "LS", "confidence": 95.0, "all_predictions": {}, "file": "fake_dir/img1.jpg"},
            {"shot_type": "MS", "confidence": 88.0, "all_predictions": {}, "file": "fake_dir/img2.png"}
        ]

        output_path = Path("fake_out/preds.csv")

        df = predict_batch(mock_model, Path("fake_dir"), output_path)

        self.assertEqual(mock_predict_image.call_count, 2)
        mock_predict_image.assert_any_call(mock_model, mock_file1)
        mock_predict_image.assert_any_call(mock_model, mock_file2)

        mock_to_csv.assert_called_once_with(output_path, index=False)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]["shot-type"], "LS")
        self.assertEqual(df.iloc[1]["shot-type"], "MS")
