import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
import torch

from cinematography_tools.model import load_model, download_model, CACHE_DIR, MODEL_FILENAME

class TestModel(unittest.TestCase):
    @patch('cinematography_tools.model.Path.exists')
    @patch('requests.get')
    def test_download_model(self, mock_get, mock_exists):
        # Case 1: Model exists
        mock_exists.return_value = True
        path = download_model(dest=CACHE_DIR)
        self.assertEqual(path, CACHE_DIR / MODEL_FILENAME)
        mock_get.assert_not_called()

        # Case 2: Model does not exist
        mock_exists.return_value = False
        mock_response = MagicMock()
        mock_response.headers = {"content-length": "100"}
        mock_response.iter_content.return_value = [b"chunk1", b"chunk2"]
        mock_get.return_value = mock_response

        with patch('builtins.open', unittest.mock.mock_open()) as mock_file:
            path = download_model(dest=CACHE_DIR)

        self.assertEqual(path, CACHE_DIR / MODEL_FILENAME)
        mock_get.assert_called_once()
        mock_file().write.assert_any_call(b"chunk1")
        mock_file().write.assert_any_call(b"chunk2")

    @patch('torch.load')
    @patch('cinematography_tools.model.download_model')
    @patch('cinematography_tools.model.build_cinematography_resnet')
    def test_load_model(self, mock_build, mock_download, mock_torch_load):
        mock_download.return_value = Path("fake_path")

        # Mock the model that build_cinematography_resnet returns
        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance # .to(device) returns itself
        mock_build.return_value = mock_model_instance

        mock_torch_load.return_value = {"fake_weights": True}

        model, data = load_model(device="cpu")

        self.assertEqual(model, mock_model_instance)
        self.assertIsNone(data)

        mock_model_instance.load_state_dict.assert_called_once_with({"fake_weights": True})
        mock_model_instance.eval.assert_called_once()

if __name__ == '__main__':
    unittest.main()
