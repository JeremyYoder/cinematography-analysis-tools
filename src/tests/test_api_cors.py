import os
import importlib
import unittest
from fastapi.testclient import TestClient

class TestAPICORS(unittest.TestCase):
    def test_cors_default(self):
        if "CORS_ORIGINS" in os.environ:
            del os.environ["CORS_ORIGINS"]

        import cinematography_tools.api as api
        importlib.reload(api)

        client = TestClient(api.app)

        response = client.options(
            "/",
            headers={
                "Origin": "http://evil.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "*")

    def test_cors_restricted(self):
        os.environ["CORS_ORIGINS"] = "http://trusted.com,https://trusted.com"

        import cinematography_tools.api as api
        importlib.reload(api)

        client = TestClient(api.app)

        # Test trusted origin
        response = client.options(
            "/",
            headers={
                "Origin": "http://trusted.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "http://trusted.com")

        # Test untrusted origin
        response = client.options(
            "/",
            headers={
                "Origin": "http://evil.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(response.status_code, 400)

        del os.environ["CORS_ORIGINS"]

if __name__ == '__main__':
    unittest.main()
