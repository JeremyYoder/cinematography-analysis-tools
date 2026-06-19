import os
import sys
import importlib
import unittest
from unittest.mock import MagicMock

# Aggressively mock heavy global dependencies
mock_torch = MagicMock()
mock_torch.nn.Module = object
sys.modules['torch'] = mock_torch
sys.modules['torch.nn'] = MagicMock()
sys.modules['torchvision'] = MagicMock()
sys.modules['torchvision.models'] = MagicMock()
sys.modules['torchvision.transforms'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['sklearn'] = MagicMock()
sys.modules['sklearn.cluster'] = MagicMock()
sys.modules['fastai'] = MagicMock()

try:
    from fastapi.testclient import TestClient
except ImportError:
    pass # we will install it

import src.cinematography_tools.api as api

class TestCORS(unittest.TestCase):
    def test_cors_default(self):
        if "CORS_ORIGINS" in os.environ:
            del os.environ["CORS_ORIGINS"]
        importlib.reload(api)
        client = TestClient(api.app)
        response = client.options("/", headers={"Origin": "http://random.com", "Access-Control-Request-Method": "GET"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "*")

    def test_cors_custom(self):
        os.environ["CORS_ORIGINS"] = "http://trusted.com, https://secure.com"
        importlib.reload(api)
        client = TestClient(api.app)

        # Test allowed origin
        response = client.options("/", headers={"Origin": "http://trusted.com", "Access-Control-Request-Method": "GET"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "http://trusted.com")

        # Test disallowed origin
        response = client.options("/", headers={"Origin": "http://hacker.com", "Access-Control-Request-Method": "GET"})
        self.assertNotEqual(response.headers.get("access-control-allow-origin"), "http://hacker.com")

if __name__ == "__main__":
    unittest.main()
