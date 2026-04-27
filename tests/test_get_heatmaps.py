import sys
import unittest
from unittest.mock import patch
import importlib.util

class TestGetHeatmaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_modules = dict(sys.modules)
        spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
        cls.get_heatmaps = importlib.util.module_from_spec(spec)
        sys.modules["get_heatmaps"] = cls.get_heatmaps
        spec.loader.exec_module(cls.get_heatmaps)

    @classmethod
    def tearDownClass(cls):
        to_remove = [k for k in sys.modules if k not in cls.original_modules]
        for k in to_remove:
            del sys.modules[k]
        sys.modules.update(cls.original_modules)

    @patch('sys.argv', ['get-heatmaps.py', '--path_img', '/my/img', '--path_hms', '/my/hms', '--alpha', '0.6'])
    @patch('cinematography_tools.heatmap.generate_heatmaps')
    def test_generate_heatmaps(self, mock_generate_heatmaps):
        self.get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base=None,
            path_img='/my/img',
            path_hms='/my/hms',
            alpha=0.6
        )

if __name__ == '__main__':
    unittest.main()
