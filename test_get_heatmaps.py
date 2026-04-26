import sys
import unittest
from unittest.mock import patch

import importlib.util
spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
get_heatmaps = importlib.util.module_from_spec(spec)
sys.modules["get_heatmaps"] = get_heatmaps
spec.loader.exec_module(get_heatmaps)

class TestGetHeatmaps(unittest.TestCase):
    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('sys.argv', ['get-heatmaps.py', '--path_base', '/fake/model', '--path_img', '/fake/img', '--path_hms', '/fake/out', '--alpha', '0.6'])
    def test_get_heatmaps_main(self, mock_generate_heatmaps):
        get_heatmaps.main()
        mock_generate_heatmaps.assert_called_once_with(
            path_base='/fake/model',
            path_img='/fake/img',
            path_hms='/fake/out',
            alpha=0.6
        )

if __name__ == '__main__':
    unittest.main()
