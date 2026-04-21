import sys
import unittest
from unittest.mock import MagicMock, patch
import os
import importlib.util

class TestGetHeatmaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("get_heatmaps", "get-heatmaps.py")
        cls.get_heatmaps = importlib.util.module_from_spec(spec)
        sys.modules["get_heatmaps"] = cls.get_heatmaps
        spec.loader.exec_module(cls.get_heatmaps)

    def test_get_heatmaps_main_no_args(self):
        with patch.object(sys, 'argv', ['get-heatmaps.py']):
            with self.assertRaises(SystemExit):
                self.get_heatmaps.main()

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    def test_get_heatmaps_main_with_args(self, mock_generate_heatmaps):
        with patch.object(sys, 'argv', ['get-heatmaps.py', '--path_img', '/fake/img/path']):
            self.get_heatmaps.main()
            mock_generate_heatmaps.assert_called_once_with(
                path_base=None,
                path_img='/fake/img/path',
                path_hms=None,
                alpha=0.5
            )

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    def test_get_heatmaps_main_with_all_args(self, mock_generate_heatmaps):
        with patch.object(sys, 'argv', ['get-heatmaps.py', '--path_base', '/fake/base', '--path_img', '/fake/img/path', '--path_hms', '/fake/hms/path', '--alpha', '0.8']):
            self.get_heatmaps.main()
            mock_generate_heatmaps.assert_called_once_with(
                path_base='/fake/base',
                path_img='/fake/img/path',
                path_hms='/fake/hms/path',
                alpha=0.8
            )

if __name__ == '__main__':
    unittest.main()
