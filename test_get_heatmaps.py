import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util

class TestGetHeatmaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # We need to temporarily mock heavy dependencies just for importing get-heatmaps.py
        # and then clean up to avoid polluting other tests
        cls.original_modules = dict(sys.modules)

        # Load get-heatmaps.py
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
    @patch('sys.argv', ['get-heatmaps.py', '--path_base', '/fake/base', '--path_img', '/fake/img'])
    def test_main_with_required_args(self, mock_generate_heatmaps):
        self.get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base='/fake/base',
            path_img='/fake/img',
            path_hms=None,
            alpha=0.5
        )

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('sys.argv', ['get-heatmaps.py', '--path_base', '/fake/base', '--path_img', '/fake/img', '--path_hms', '/fake/hms', '--alpha', '0.7'])
    def test_main_with_optional_args(self, mock_generate_heatmaps):
        self.get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base='/fake/base',
            path_img='/fake/img',
            path_hms='/fake/hms',
            alpha=0.7
        )

if __name__ == '__main__':
    unittest.main()
