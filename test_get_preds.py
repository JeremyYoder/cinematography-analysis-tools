import sys
import unittest
from unittest.mock import patch
import importlib.util
import cinematography_tools.predict

class TestGetPreds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # We dynamically load get-preds.py because it's a script at the root level
        # with a hyphen in its name
        cls.original_modules = dict(sys.modules)

        spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
        cls.get_preds = importlib.util.module_from_spec(spec)
        sys.modules["get_preds"] = cls.get_preds
        spec.loader.exec_module(cls.get_preds)

    @classmethod
    def tearDownClass(cls):
        # Restore original sys.modules to prevent global state pollution
        to_remove = [k for k in sys.modules if k not in cls.original_modules]
        for k in to_remove:
            del sys.modules[k]
        sys.modules.update(cls.original_modules)

    @patch('cinematography_tools.predict.run_predictions')
    @patch('sys.argv', ['get-preds.py', '--path_img', '/test/img'])
    def test_main_minimal_args(self, mock_run_predictions):
        self.get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base=None,
            path_img='/test/img',
            path_preds=None
        )

    @patch('cinematography_tools.predict.run_predictions')
    @patch('sys.argv', ['get-preds.py', '--path_base', '/test/base', '--path_img', '/test/img', '--path_preds', '/test/preds'])
    def test_main_all_args(self, mock_run_predictions):
        self.get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base='/test/base',
            path_img='/test/img',
            path_preds='/test/preds'
        )

if __name__ == '__main__':
    unittest.main()
