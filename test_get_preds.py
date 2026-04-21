import sys
import unittest
from unittest.mock import MagicMock, patch
import os
from pathlib import Path
import importlib.util

class TestGetPreds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Dynamically load the get-preds.py module
        spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
        cls.get_preds = importlib.util.module_from_spec(spec)
        sys.modules["get_preds"] = cls.get_preds
        spec.loader.exec_module(cls.get_preds)

    def test_get_preds_main_no_args(self):
        with patch.object(sys, 'argv', ['get-preds.py']):
            with self.assertRaises(SystemExit):
                self.get_preds.main()

    @patch('cinematography_tools.predict.run_predictions')
    def test_get_preds_main_with_args(self, mock_run_predictions):
        with patch.object(sys, 'argv', ['get-preds.py', '--path_img', '/fake/img/path']):
            self.get_preds.main()
            mock_run_predictions.assert_called_once_with(
                path_base=None,
                path_img='/fake/img/path',
                path_preds=None
            )

    @patch('cinematography_tools.predict.run_predictions')
    def test_get_preds_main_with_all_args(self, mock_run_predictions):
        with patch.object(sys, 'argv', ['get-preds.py', '--path_base', '/fake/base', '--path_img', '/fake/img/path', '--path_preds', '/fake/preds/path']):
            self.get_preds.main()
            mock_run_predictions.assert_called_once_with(
                path_base='/fake/base',
                path_img='/fake/img/path',
                path_preds='/fake/preds/path'
            )

if __name__ == '__main__':
    unittest.main()
