import unittest
import argparse
import sys
import os
from unittest.mock import patch

sys.path.insert(0, os.path.abspath('src'))

from cinematography_tools.cli import cmd_predict, cmd_heatmap, cmd_palette

class TestCLI(unittest.TestCase):
    @patch('cinematography_tools.predict.run_predictions')
    def test_cmd_predict(self, mock_run_predictions):
        args = argparse.Namespace(input='fake_input', output='fake_output', model_path=None)
        cmd_predict(args)
        mock_run_predictions.assert_called_once_with(path_base=None, path_img='fake_input', path_preds='fake_output')

    @patch('cinematography_tools.heatmap.generate_heatmaps')
    def test_cmd_heatmap(self, mock_generate_heatmaps):
        args = argparse.Namespace(input='fake_input', output='fake_output', alpha=0.5, model_path=None)
        cmd_heatmap(args)
        mock_generate_heatmaps.assert_called_once_with(path_base=None, path_img='fake_input', path_hms='fake_output', alpha=0.5)

    @patch('cinematography_tools.color.extract_palettes_batch')
    @patch('cinematography_tools.utils.discover_images')
    def test_cmd_palette_dir(self, mock_discover_images, mock_extract_palettes_batch):
        with patch('pathlib.Path.is_file', return_value=False):
            mock_discover_images.return_value = ['image1.jpg']
            mock_extract_palettes_batch.return_value = []

            args = argparse.Namespace(input='fake_dir', output=None, colors=5)
            cmd_palette(args)

            mock_discover_images.assert_called_once()
            mock_extract_palettes_batch.assert_called_once_with(['image1.jpg'], n_colors=5)

if __name__ == '__main__':
    unittest.main()
