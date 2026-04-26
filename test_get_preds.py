import sys
import unittest
from unittest.mock import patch

import importlib.util
spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
get_preds = importlib.util.module_from_spec(spec)
sys.modules["get_preds"] = get_preds
spec.loader.exec_module(get_preds)

class TestGetPreds(unittest.TestCase):
    @patch('cinematography_tools.predict.run_predictions')
    @patch('sys.argv', ['get-preds.py', '--path_base', '/fake/model', '--path_img', '/fake/img', '--path_preds', '/fake/out'])
    def test_get_preds_main(self, mock_run_predictions):
        get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base='/fake/model',
            path_img='/fake/img',
            path_preds='/fake/out'
        )

if __name__ == '__main__':
    unittest.main()
