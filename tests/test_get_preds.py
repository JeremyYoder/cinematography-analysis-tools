import sys
import unittest
from unittest.mock import patch
import importlib.util

# Ensure the target module is explicitly imported before the test class or patch decorator
import cinematography_tools.predict

class TestGetPreds(unittest.TestCase):
    @patch('cinematography_tools.predict.run_predictions')
    def test_get_preds_wrapper(self, mock_run_predictions):
        # Mock sys.argv as if the script was called from command line
        test_args = ['get-preds.py', '--path_base', '/fake/base', '--path_img', '/fake/img', '--path_preds', '/fake/preds']

        with patch.object(sys, 'argv', test_args):
            # Dynamically load the module to simulate execution
            spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
            get_preds = importlib.util.module_from_spec(spec)

            # Execute module. __name__ is not __main__ so it doesn't call main() automatically
            spec.loader.exec_module(get_preds)

            # Call main manually
            get_preds.main()

            # Assert the underlying function was called with the correct parameters
            mock_run_predictions.assert_called_once_with(
                path_base='/fake/base',
                path_img='/fake/img',
                path_preds='/fake/preds'
            )

    @patch('cinematography_tools.predict.run_predictions')
    def test_get_preds_wrapper_required_only(self, mock_run_predictions):
        # Mock sys.argv with only the required parameter
        test_args = ['get-preds.py', '--path_img', '/fake/img']

        with patch.object(sys, 'argv', test_args):
            spec = importlib.util.spec_from_file_location("get_preds", "get-preds.py")
            get_preds = importlib.util.module_from_spec(spec)

            spec.loader.exec_module(get_preds)
            get_preds.main()

            mock_run_predictions.assert_called_once_with(
                path_base=None,
                path_img='/fake/img',
                path_preds=None
            )

if __name__ == '__main__':
    unittest.main()
