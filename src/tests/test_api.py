import unittest
import sys
from unittest.mock import MagicMock, patch
import os
import importlib
from fastapi.testclient import TestClient

class TestAPI(unittest.TestCase):
    @patch.dict(sys.modules, {'cinematography_tools.model': MagicMock(), 'cinematography_tools.predict': MagicMock(), 'cinematography_tools.color': MagicMock()})
    def test_api_cors(self):
        os.environ["CORS_ORIGINS"] = "http://localhost:3000,http://example.com"
        import cinematography_tools.api as api
        importlib.reload(api)

        client = TestClient(api.app)

        response = client.options("/", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:3000")

        response = client.options("/", headers={"Origin": "http://evil.com", "Access-Control-Request-Method": "GET"})
        self.assertEqual(response.status_code, 400)

if __name__ == "__main__":
    unittest.main()
