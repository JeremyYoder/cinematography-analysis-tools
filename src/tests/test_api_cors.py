import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Create a mock for Torch's nn.Module if it is used as a base class
mock_torch = MagicMock()
mock_torch.nn.Module = object

# Setup all mocks
mocks = {
    'torch': mock_torch,
    'torchvision': MagicMock(),
    'torchvision.transforms': MagicMock(),
    'numpy': MagicMock(),
    'pandas': MagicMock(),
    'PIL': MagicMock(),
    'scikit-learn': MagicMock(),
    'sklearn': MagicMock(),
    'sklearn.cluster': MagicMock(),
    'src.cinematography_tools.model': MagicMock(),
    'src.cinematography_tools.predict': MagicMock(),
    'src.cinematography_tools.color': MagicMock()
}

class TestAPICORS(unittest.TestCase):
    def test_cors_default(self):
        with patch.dict(sys.modules, mocks):
            import importlib
            from src.cinematography_tools import api

            if "CORS_ORIGINS" in os.environ:
                del os.environ["CORS_ORIGINS"]

            importlib.reload(api)
            from fastapi.testclient import TestClient
            client = TestClient(api.app)

            response = client.options("/", headers={"Origin": "http://evil.com", "Access-Control-Request-Method": "GET"})
            self.assertEqual(response.headers.get("access-control-allow-origin"), "*")

    def test_cors_configured(self):
        with patch.dict(sys.modules, mocks):
            import importlib
            from src.cinematography_tools import api

            with patch.dict(os.environ, {"CORS_ORIGINS": "http://localhost:3000,https://my.domain.com"}):
                importlib.reload(api)
                from fastapi.testclient import TestClient
                client = TestClient(api.app)

                # Request from allowed origin
                response = client.options("/", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
                self.assertEqual(response.headers.get("access-control-allow-origin"), "http://localhost:3000")

                # Request from disallowed origin
                response = client.options("/", headers={"Origin": "http://evil.com", "Access-Control-Request-Method": "GET"})
                self.assertNotEqual(response.headers.get("access-control-allow-origin"), "http://evil.com")
                self.assertNotIn("access-control-allow-origin", response.headers)

if __name__ == '__main__':
    unittest.main()
