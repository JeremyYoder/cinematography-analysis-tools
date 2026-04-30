import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util
import importlib.machinery

import cinematography_tools.heatmap

class TestGetHeatmaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_modules = dict(sys.modules)

    @classmethod
    def tearDownClass(cls):
        to_remove = [k for k in sys.modules if k not in cls.original_modules]
        for k in to_remove:
            del sys.modules[k]
        sys.modules.update(cls.original_modules)

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    def test_generate_heatmaps(self, mock_generate_heatmaps):
        test_args = ['get-heatmaps.py', '--path_base', '/base', '--path_img', '/img', '--path_hms', '/hms', '--alpha', '0.8']
        with patch.object(sys, 'argv', test_args):
            loader = importlib.machinery.SourceFileLoader("get_heatmaps", "get-heatmaps.py")
            spec = importlib.util.spec_from_loader(loader.name, loader)
            get_heatmaps = importlib.util.module_from_spec(spec)
            sys.modules["get_heatmaps"] = get_heatmaps
            spec.loader.exec_module(get_heatmaps)
            get_heatmaps.main()

        mock_generate_heatmaps.assert_called_once_with(
            path_base='/base',
            path_img='/img',
            path_hms='/hms',
            alpha=0.8
        )

if __name__ == '__main__':
    unittest.main()
