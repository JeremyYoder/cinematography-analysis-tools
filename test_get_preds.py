import sys
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
from pathlib import Path
import importlib.util

spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
get_preds = importlib.util.module_from_spec(spec)
sys.modules["get_preds"] = get_preds
spec.loader.exec_module(get_preds)

class TestGetPreds(unittest.TestCase):
    @patch('cinematography_tools.predict.run_predictions')
    @patch('argparse.ArgumentParser.parse_args')
    def test_main_calls_run_predictions(self, mock_parse_args, mock_run_predictions):
        mock_args = MagicMock()
        mock_args.path_base = '/fake/base'
        mock_args.path_img = '/fake/img'
        mock_args.path_preds = '/fake/preds'
        mock_parse_args.return_value = mock_args

        get_preds.main()

        mock_run_predictions.assert_called_once_with(
            path_base='/fake/base',
            path_img='/fake/img',
            path_preds='/fake/preds',
        )

if __name__ == '__main__':
    unittest.main()
