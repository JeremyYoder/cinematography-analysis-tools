import sys
import unittest
from unittest.mock import patch
import importlib.util

spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
get_heatmaps = importlib.util.module_from_spec(spec)
sys.modules["get_heatmaps"] = get_heatmaps
spec.loader.exec_module(get_heatmaps)

class TestGetHeatmaps(unittest.TestCase):
    @patch('sys.argv', ['get-heatmaps.py', '--path_img', '/fake/img/path'])
    @patch('cinematography_tools.heatmap.generate_heatmaps')
    def test_main(self, mock_generate_heatmaps):
        get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base=None,
            path_img='/fake/img/path',
            path_hms=None,
            alpha=0.5
        )

    @patch('sys.argv', ['get-heatmaps.py', '--path_img', '/fake/img/path', '--path_hms', '/fake/hms/path', '--alpha', '0.8'])
    @patch('cinematography_tools.heatmap.generate_heatmaps')
    def test_main_with_args(self, mock_generate_heatmaps):
        get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base=None,
            path_img='/fake/img/path',
            path_hms='/fake/hms/path',
            alpha=0.8
        )

if __name__ == '__main__':
    unittest.main()
