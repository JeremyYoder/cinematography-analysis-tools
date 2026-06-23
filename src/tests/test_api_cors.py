import os
import importlib
import unittest
from unittest.mock import MagicMock, patch
import sys

# Prepare the mock dictionary
mock_torch = MagicMock()
mock_torch.nn.Module = object
mock_torch.nn = MagicMock()

mocked_modules = {
    'torch': mock_torch,
    'torch.nn': mock_torch.nn,
    'torch.nn.functional': MagicMock(),
    'torchvision': MagicMock(),
    'torchvision.models': MagicMock(),
    'torchvision.transforms': MagicMock(),
    'matplotlib': MagicMock(),
    'matplotlib.pyplot': MagicMock(),
    'pandas': MagicMock(),
    'scipy': MagicMock(),
    'sklearn': MagicMock(),
    'sklearn.cluster': MagicMock(),
    'numpy': MagicMock()
}

from fastapi.testclient import TestClient

class TestAPICORS(unittest.TestCase):
    @patch.dict(sys.modules, mocked_modules)
    def test_cors_default_no_wildcard(self):
        os.environ.pop("CORS_ORIGINS", None)
        import src.cinematography_tools.api as api
        importlib.reload(api)
        client = TestClient(api.app)
        response = client.options("/", headers={"Origin": "http://evil.com", "Access-Control-Request-Method": "GET"})
        self.assertNotIn("http://evil.com", response.headers.get("access-control-allow-origin", ""))

    @patch.dict(sys.modules, mocked_modules)
    def test_cors_custom_origin(self):
        os.environ["CORS_ORIGINS"] = "http://localhost:3000,https://myextension.com"
        import src.cinematography_tools.api as api
        importlib.reload(api)
        client = TestClient(api.app)

        # Test allowed origin
        response = client.options("/", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
        self.assertEqual(response.headers.get("access-control-allow-origin"), "http://localhost:3000")

        # Test disallowed origin
        response = client.options("/", headers={"Origin": "http://evil.com", "Access-Control-Request-Method": "GET"})
        self.assertNotEqual(response.headers.get("access-control-allow-origin"), "http://evil.com")

if __name__ == "__main__":
    unittest.main()
