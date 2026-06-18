import unittest
import sys
from unittest.mock import patch, MagicMock

# Only mock what is absolutely necessary or not globally so that torchvision works
from fastapi.testclient import TestClient

class TestAPI(unittest.TestCase):
    @patch('cinematography_tools.api.model')
    @patch('cinematography_tools.model.load_model')
    def test_read_root(self, mock_load_model, mock_api_model):
        from cinematography_tools.api import app
        self.client = TestClient(app)
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("status", response.json())
        self.assertEqual(response.json()["status"], "online")

if __name__ == '__main__':
    unittest.main()
