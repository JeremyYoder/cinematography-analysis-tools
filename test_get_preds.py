import sys
import unittest
from unittest.mock import patch
import importlib.util

spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
get_preds = importlib.util.module_from_spec(spec)
sys.modules["get_preds"] = get_preds
spec.loader.exec_module(get_preds)

class TestGetPreds(unittest.TestCase):
    @patch('sys.argv', ['get-preds.py', '--path_img', '/fake/img/path'])
    @patch('cinematography_tools.predict.run_predictions')
    def test_main(self, mock_run_predictions):
        get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base=None,
            path_img='/fake/img/path',
            path_preds=None
        )

    @patch('sys.argv', ['get-preds.py', '--path_img', '/fake/img/path', '--path_preds', '/fake/preds/path'])
    @patch('cinematography_tools.predict.run_predictions')
    def test_main_with_path_preds(self, mock_run_predictions):
        get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base=None,
            path_img='/fake/img/path',
            path_preds='/fake/preds/path'
        )

if __name__ == '__main__':
    unittest.main()
