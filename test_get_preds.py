import sys
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
import os
from pathlib import Path

# Load get_preds
import importlib.util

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
            path_preds=None,
        )

    @patch('cinematography_tools.predict.run_predictions')
    @patch('sys.argv', ['get-preds.py', '--path_img', '/fake/img/path', '--path_preds', '/fake/preds/path', '--path_base', '/base/path'])
    def test_main_with_all_args(self, mock_run_predictions):
        get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base='/base/path',
            path_img='/fake/img/path',
            path_preds='/fake/preds/path',
        )

if __name__ == '__main__':
    unittest.main()
