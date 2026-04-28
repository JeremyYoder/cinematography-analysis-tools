import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util

class TestGetPreds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # We need to temporarily mock heavy dependencies just for importing get-preds.py
        # and then clean up to avoid polluting other tests
        cls.original_modules = dict(sys.modules)

        # Load get-preds.py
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
    @patch('sys.argv', ['get-preds.py', '--path_base', '/fake/base', '--path_img', '/fake/img'])
    def test_main_with_required_args(self, mock_run_predictions):
        self.get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base='/fake/base',
            path_img='/fake/img',
            path_preds=None
        )

    @patch('cinematography_tools.predict.run_predictions')
    @patch('sys.argv', ['get-preds.py', '--path_base', '/fake/base', '--path_img', '/fake/img', '--path_preds', '/fake/preds'])
    def test_main_with_optional_args(self, mock_run_predictions):
        self.get_preds.main()
        mock_run_predictions.assert_called_once_with(
            path_base='/fake/base',
            path_img='/fake/img',
            path_preds='/fake/preds'
        )

if __name__ == '__main__':
    unittest.main()
