import sys
import unittest
from unittest.mock import patch
import importlib.util
import cinematography_tools.heatmap

class TestGetHeatmaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # We dynamically load get-heatmaps.py because it's a script at the root level
        # with a hyphen in its name
        cls.original_modules = dict(sys.modules)

        spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
        cls.get_heatmaps = importlib.util.module_from_spec(spec)
        sys.modules["get_heatmaps"] = cls.get_heatmaps
        spec.loader.exec_module(cls.get_heatmaps)

    @classmethod
    def tearDownClass(cls):
        # Restore original sys.modules to prevent global state pollution
        to_remove = [k for k in sys.modules if k not in cls.original_modules]
        for k in to_remove:
            del sys.modules[k]
        sys.modules.update(cls.original_modules)

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('sys.argv', ['get-heatmaps.py', '--path_img', '/test/img'])
    def test_main_minimal_args(self, mock_generate_heatmaps):
        self.get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base=None,
            path_img='/test/img',
            path_hms=None,
            alpha=0.5
        )

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('sys.argv', ['get-heatmaps.py', '--path_base', '/test/base', '--path_img', '/test/img', '--path_hms', '/test/hms', '--alpha', '0.8'])
    def test_main_all_args(self, mock_generate_heatmaps):
        self.get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base='/test/base',
            path_img='/test/img',
            path_hms='/test/hms',
            alpha=0.8
        )

if __name__ == '__main__':
    unittest.main()
