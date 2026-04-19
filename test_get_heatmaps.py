import sys
import unittest
from unittest.mock import MagicMock, patch
import os
import importlib.util

spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
get_heatmaps = importlib.util.module_from_spec(spec)
sys.modules["get_heatmaps"] = get_heatmaps
spec.loader.exec_module(get_heatmaps)

class TestGetHeatmaps(unittest.TestCase):
    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('sys.argv', ['get-heatmaps.py', '--path_img', '/fake/img/path'])
    def test_main(self, mock_generate_heatmaps):
        get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base=None,
            path_img='/fake/img/path',
            path_hms=None,
            alpha=0.5,
        )

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('sys.argv', ['get-heatmaps.py', '--path_img', '/fake/img/path', '--path_hms', '/fake/hms', '--path_base', '/base', '--alpha', '0.8'])
    def test_main_all_args(self, mock_generate_heatmaps):
        get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base='/base',
            path_img='/fake/img/path',
            path_hms='/fake/hms',
            alpha=0.8,
        )

if __name__ == '__main__':
    unittest.main()
