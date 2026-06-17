import sys
import unittest
import os
from unittest.mock import MagicMock

# Mock heavy dependencies
mock_torch = MagicMock()
mock_torch.nn.Module = object
sys.modules['torch'] = mock_torch
sys.modules['torch.nn'] = mock_torch.nn
sys.modules['torchvision'] = MagicMock()
sys.modules['torchvision.models'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['sklearn'] = MagicMock()
sys.modules['PIL'] = MagicMock()
sys.modules['PIL.Image'] = MagicMock()

# Set environment variable before importing app
os.environ["CORS_ORIGINS"] = "http://allowed.com"

from fastapi.testclient import TestClient
from cinematography_tools.api import app

class TestCORS(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_cors_allowed_origin(self):
        response = self.client.options("/", headers={"Origin": "http://allowed.com", "Access-Control-Request-Method": "GET"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("access-control-allow-origin", response.headers)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://allowed.com")

    def test_cors_disallowed_origin(self):
        response = self.client.options("/", headers={"Origin": "http://disallowed.com", "Access-Control-Request-Method": "GET"})
        self.assertEqual(response.status_code, 400) # Preflight fails

if __name__ == "__main__":
    unittest.main()
