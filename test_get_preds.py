import sys
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
import os
from pathlib import Path
import importlib.util

class TestGetPreds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Prevent torch double import issue in unittests
        cls.original_modules = dict(sys.modules)

        # Load get-preds.py
        spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
        cls.get_preds = importlib.util.module_from_spec(spec)
        sys.modules["get_preds"] = cls.get_preds
        spec.loader.exec_module(cls.get_preds)

    @classmethod
    def tearDownClass(cls):
        # Restore original sys.modules
        to_remove = [k for k in sys.modules if k not in cls.original_modules]
        for k in to_remove:
            del sys.modules[k]
        sys.modules.update(cls.original_modules)

    @patch('sys.argv', ['get-preds.py', '--path_img', '/fake/img/path'])
    @patch('cinematography_tools.predict.run_predictions')
    def test_main_calls_run_predictions(self, mock_run_predictions):
        self.get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base=None,
            path_img='/fake/img/path',
            path_preds=None
        )

    @patch('sys.argv', ['get-preds.py', '--path_base', '/base', '--path_img', '/fake/img/path', '--path_preds', '/preds'])
    @patch('cinematography_tools.predict.run_predictions')
    def test_main_calls_run_predictions_all_args(self, mock_run_predictions):
        self.get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base='/base',
            path_img='/fake/img/path',
            path_preds='/preds'
        )

if __name__ == '__main__':
    unittest.main()
