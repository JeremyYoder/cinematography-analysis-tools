import unittest
import os
import io
from unittest.mock import patch
from fastapi.testclient import TestClient

# We patch os.environ BEFORE importing the app
with patch.dict(os.environ, {"ALLOWED_ORIGINS": "http://localhost:3000,https://example.com"}):
    from cinematography_tools.api import app

client = TestClient(app)

class TestAPISecurity(unittest.TestCase):
    def test_cors_headers_allowed_origin(self):
        response = client.options(
            "/predict/image",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST"
            }
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("access-control-allow-origin", response.headers)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:3000")

    def test_cors_headers_disallowed_origin(self):
        response = client.options(
            "/predict/image",
            headers={
                "Origin": "http://evil.com",
                "Access-Control-Request-Method": "POST"
            }
        )
        # Preflight fails or returns 400 when origin is not allowed
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("access-control-allow-origin", response.headers)

    @patch("cinematography_tools.api.predict_image")
    def test_error_leakage_predict_image(self, mock_predict):
        mock_predict.side_effect = RuntimeError("Sensitive internal database connection error")

        # We need a valid image file to bypass the content-type check and reach the predict_image function
        # Create a dummy image
        from PIL import Image
        img = Image.new('RGB', (10, 10), color = 'red')
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)

        files = {"file": ("test.jpg", img_byte_arr, "image/jpeg")}

        response = client.post("/predict/image", files=files)
        self.assertEqual(response.status_code, 500)

        data = response.json()
        self.assertEqual(data["detail"], "Internal server error")
        self.assertNotIn("Sensitive internal", response.text)

    @patch("cinematography_tools.api.extract_palette")
    def test_error_leakage_extract_colors(self, mock_extract):
        mock_extract.side_effect = ValueError("Index out of bounds in some internal array")

        from PIL import Image
        img = Image.new('RGB', (10, 10), color = 'blue')
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)

        files = {"file": ("test.jpg", img_byte_arr, "image/jpeg")}

        response = client.post("/predict/colors", files=files)
        self.assertEqual(response.status_code, 500)

        data = response.json()
        self.assertEqual(data["detail"], "Internal server error")
        self.assertNotIn("Index out of bounds", response.text)

if __name__ == "__main__":
    unittest.main()
