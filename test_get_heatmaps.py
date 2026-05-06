import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util

spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
get_heatmaps = importlib.util.module_from_spec(spec)
sys.modules["get_heatmaps"] = get_heatmaps
spec.loader.exec_module(get_heatmaps)

class TestGetHeatmaps(unittest.TestCase):
    @patch('cinematography_tools.heatmap.generate_heatmaps')
    @patch('argparse.ArgumentParser.parse_args')
    def test_main_calls_generate_heatmaps(self, mock_parse_args, mock_generate_heatmaps):
        mock_args = MagicMock()
        mock_args.path_base = '/fake/base'
        mock_args.path_img = '/fake/img'
        mock_args.path_hms = '/fake/hms'
        mock_args.alpha = 0.8
        mock_parse_args.return_value = mock_args

        get_heatmaps.main()

        mock_generate_heatmaps.assert_called_once_with(
            path_base='/fake/base',
            path_img='/fake/img',
            path_hms='/fake/hms',
            alpha=0.8,
        )

if __name__ == '__main__':
    unittest.main()
