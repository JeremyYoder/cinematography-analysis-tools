import unittest
from fastapi.testclient import TestClient
import os
from unittest.mock import patch

# Patch environment BEFORE importing the app
with patch.dict(os.environ, {"CORS_ALLOWED_ORIGINS": "http://localhost:8000"}):
    from cinematography_tools.api import app

class TestApiSecurity(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_cors_allowed_origin(self):
        response = self.client.options(
            "/",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("access-control-allow-origin", response.headers)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:8000")

    def test_cors_disallowed_origin(self):
        response = self.client.options(
            "/",
            headers={
                "Origin": "http://evil.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_error_leakage(self):
        # Send a corrupt file to trigger an exception
        response = self.client.post("/predict/image", files={"file": ("test.jpg", b"bad data", "image/jpeg")})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Internal server error")
