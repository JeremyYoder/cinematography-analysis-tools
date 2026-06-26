import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import importlib

class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock_torch = MagicMock()
        cls.mock_torch.nn.Module = object
        cls.mock_torch_nn = MagicMock()

        cls.mock_torchvision = MagicMock()
        cls.mock_torchvision_models = MagicMock()
        cls.mock_torchvision_transforms = MagicMock()

        cls.mock_pandas = MagicMock()
        cls.mock_scipy = MagicMock()
        cls.mock_sklearn = MagicMock()
        cls.mock_numpy = MagicMock()

        cls.mock_modules = {
            'pandas': cls.mock_pandas,
            'scipy': cls.mock_scipy,
            'sklearn': cls.mock_sklearn,
            'sklearn.cluster': MagicMock(),
            'numpy': cls.mock_numpy,
            'torch': cls.mock_torch,
            'torch.nn': cls.mock_torch_nn,
            'torch.nn.functional': MagicMock(),
            'torchvision': cls.mock_torchvision,
            'torchvision.models': cls.mock_torchvision_models,
            'torchvision.transforms': cls.mock_torchvision_transforms,
        }

    def setUp(self):
        # We need to make sure we don't carry over the app state between tests
        if 'cinematography_tools.api' in sys.modules:
            del sys.modules['cinematography_tools.api']

    def test_read_root(self):
        with patch.dict(sys.modules, self.mock_modules):
            import cinematography_tools.api as api
            from fastapi.testclient import TestClient
            client = TestClient(api.app)

            response = client.get("/")
            self.assertEqual(response.status_code, 200)
            self.assertIn("status", response.json())
            self.assertEqual(response.json()["status"], "online")

    def test_cors_default(self):
        with patch.dict(sys.modules, self.mock_modules):
            import cinematography_tools.api as api
            from fastapi.testclient import TestClient
            client = TestClient(api.app)

            # By default CORS_ORIGINS is not set, so it should be "*"
            response = client.options(
                "/",
                headers={
                    "Origin": "http://example.com",
                    "Access-Control-Request-Method": "GET"
                }
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers.get("access-control-allow-origin"), "*")

    @patch.dict(os.environ, {"CORS_ORIGINS": "http://localhost:3000,https://secure.com"})
    def test_cors_custom_origins(self):
        with patch.dict(sys.modules, self.mock_modules):
            import cinematography_tools.api as api
            from fastapi.testclient import TestClient
            client = TestClient(api.app)

            # Request from allowed origin
            response_allowed = client.options(
                "/",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "GET"
                }
            )
            self.assertEqual(response_allowed.status_code, 200)
            self.assertEqual(response_allowed.headers.get("access-control-allow-origin"), "http://localhost:3000")

            # Request from disallowed origin
            response_disallowed = client.options(
                "/",
                headers={
                    "Origin": "http://malicious.com",
                    "Access-Control-Request-Method": "GET"
                }
            )
            self.assertEqual(response_disallowed.status_code, 400) # FastAPI CORS returns 400 for disallowed origins

if __name__ == "__main__":
    unittest.main()
