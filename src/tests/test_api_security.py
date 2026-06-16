import unittest
import sys
from unittest.mock import MagicMock, patch

# Aggressively mock heavy dependencies
mock_torch = MagicMock()
mock_torch.nn = MagicMock()
mock_torch.nn.Module = object
sys.modules['torch'] = mock_torch
sys.modules['torch.nn'] = mock_torch.nn
sys.modules['torchvision'] = MagicMock()
sys.modules['torchvision.models'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['sklearn'] = MagicMock()

from fastapi.testclient import TestClient
from cinematography_tools.api import app

client = TestClient(app)

class TestAPISecurity(unittest.TestCase):
    @patch('cinematography_tools.api.predict_image')
    def test_predict_image_error_leakage(self, mock_predict):
        mock_predict.side_effect = Exception("Secret stack trace info")
        files = {'file': ('test.jpg', b'fake image data', 'image/jpeg')}
        response = client.post("/predict/image", files=files)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("Secret stack trace info", response.text)
        self.assertIn("Internal server error", response.text)

    @patch('cinematography_tools.api.extract_palette')
    def test_extract_colors_error_leakage(self, mock_extract):
        mock_extract.side_effect = Exception("Secret stack trace info")
        files = {'file': ('test.jpg', b'fake image data', 'image/jpeg')}
        response = client.post("/predict/colors", files=files)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("Secret stack trace info", response.text)
        self.assertIn("Internal server error", response.text)
