import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib.util

class TestGetPreds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Dynamically load the get-preds.py script
        spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
        cls.get_preds = importlib.util.module_from_spec(spec)
        sys.modules["get_preds"] = cls.get_preds
        spec.loader.exec_module(cls.get_preds)

    @patch("get_preds.argparse.ArgumentParser.parse_args")
    @patch("cinematography_tools.predict.run_predictions")
    def test_main_calls_run_predictions(self, mock_run_predictions, mock_parse_args):
        # Setup mock arguments
        mock_args = MagicMock()
        mock_args.path_base = "/fake/base"
        mock_args.path_img = "/fake/img"
        mock_args.path_preds = "/fake/preds"
        mock_parse_args.return_value = mock_args

        # Call main
        self.get_preds.main()

        # Verify run_predictions was called with correct arguments
        mock_run_predictions.assert_called_once_with(
            path_base="/fake/base",
            path_img="/fake/img",
            path_preds="/fake/preds",
        )

    @patch("get_preds.argparse.ArgumentParser.parse_args")
    @patch("cinematography_tools.predict.run_predictions")
    def test_main_calls_run_predictions_default_args(self, mock_run_predictions, mock_parse_args):
        # Setup mock arguments with some defaults
        mock_args = MagicMock()
        mock_args.path_base = None
        mock_args.path_img = "/fake/img"
        mock_args.path_preds = None
        mock_parse_args.return_value = mock_args

        # Call main
        self.get_preds.main()

        # Verify run_predictions was called with correct arguments
        mock_run_predictions.assert_called_once_with(
            path_base=None,
            path_img="/fake/img",
            path_preds=None,
        )

if __name__ == '__main__':
    unittest.main()
