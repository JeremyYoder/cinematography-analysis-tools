import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util
import importlib.machinery

import cinematography_tools.predict

class TestGetPreds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_modules = dict(sys.modules)

    @classmethod
    def tearDownClass(cls):
        to_remove = [k for k in sys.modules if k not in cls.original_modules]
        for k in to_remove:
            del sys.modules[k]
        sys.modules.update(cls.original_modules)

    @patch('cinematography_tools.predict.run_predictions')
    def test_save_preds(self, mock_run_predictions):
        test_args = ['get-preds.py', '--path_base', '/base', '--path_img', '/img']
        with patch.object(sys, 'argv', test_args):
            loader = importlib.machinery.SourceFileLoader("get_preds", "get-preds.py")
            spec = importlib.util.spec_from_loader(loader.name, loader)
            get_preds = importlib.util.module_from_spec(spec)
            sys.modules["get_preds"] = get_preds
            spec.loader.exec_module(get_preds)
            get_preds.main()

        mock_run_predictions.assert_called_once_with(
            path_base='/base',
            path_img='/img',
            path_preds=None
        )

    @patch('cinematography_tools.predict.run_predictions')
    def test_save_preds_with_path_preds(self, mock_run_predictions):
        test_args = ['get-preds.py', '--path_base', '/base', '--path_img', '/img', '--path_preds', '/preds']
        with patch.object(sys, 'argv', test_args):
            loader = importlib.machinery.SourceFileLoader("get_preds", "get-preds.py")
            spec = importlib.util.spec_from_loader(loader.name, loader)
            get_preds = importlib.util.module_from_spec(spec)
            sys.modules["get_preds"] = get_preds
            spec.loader.exec_module(get_preds)
            get_preds.main()

        mock_run_predictions.assert_called_once_with(
            path_base='/base',
            path_img='/img',
            path_preds='/preds'
        )

if __name__ == '__main__':
    unittest.main()
