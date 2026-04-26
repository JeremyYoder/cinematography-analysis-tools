import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util

class TestGetHeatmaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
        cls.get_heatmaps = importlib.util.module_from_spec(spec)
        sys.modules["get_heatmaps"] = cls.get_heatmaps
        spec.loader.exec_module(cls.get_heatmaps)

    @patch("get_heatmaps.argparse.ArgumentParser.parse_args")
    @patch("cinematography_tools.heatmap.generate_heatmaps")
    def test_main_calls_generate_heatmaps(self, mock_generate_heatmaps, mock_parse_args):
        # Setup mock arguments
        mock_args = MagicMock()
        mock_args.path_base = "/fake/base"
        mock_args.path_img = "/fake/img"
        mock_args.path_hms = "/fake/hms"
        mock_args.alpha = 0.7
        mock_parse_args.return_value = mock_args

        # Call main
        self.get_heatmaps.main()

        # Verify generate_heatmaps was called with correct arguments
        mock_generate_heatmaps.assert_called_once_with(
            path_base="/fake/base",
            path_img="/fake/img",
            path_hms="/fake/hms",
            alpha=0.7,
        )

    @patch("get_heatmaps.argparse.ArgumentParser.parse_args")
    @patch("cinematography_tools.heatmap.generate_heatmaps")
    def test_main_calls_generate_heatmaps_default_args(self, mock_generate_heatmaps, mock_parse_args):
        # Setup mock arguments with some defaults
        mock_args = MagicMock()
        mock_args.path_base = None
        mock_args.path_img = "/fake/img"
        mock_args.path_hms = None
        mock_args.alpha = 0.5
        mock_parse_args.return_value = mock_args

        # Call main
        self.get_heatmaps.main()

        # Verify generate_heatmaps was called with correct arguments
        mock_generate_heatmaps.assert_called_once_with(
            path_base=None,
            path_img="/fake/img",
            path_hms=None,
            alpha=0.5,
        )

if __name__ == '__main__':
    unittest.main()
