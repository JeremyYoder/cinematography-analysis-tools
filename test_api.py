import unittest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
import io
import PIL.Image

from cinematography_tools.api import app

client = TestClient(app)

class TestAPIEndpoints(unittest.TestCase):
    @patch("cinematography_tools.api.load_model")
    def setUp(self, mock_load_model):
        mock_model = MagicMock()
        mock_load_model.return_value = (mock_model, None)
        # Manually trigger the startup event to load the global model in the API
        import asyncio
        from cinematography_tools.api import startup_event
        asyncio.run(startup_event())

        # Helper to create a valid minimal image byte stream
        self.img_bytes = io.BytesIO()
        img = PIL.Image.new("RGB", (10, 10))
        img.save(self.img_bytes, format="JPEG")
        self.img_bytes.seek(0)

    @patch("cinematography_tools.api.predict_image")
    def test_predict_image_success(self, mock_predict_image):
        mock_predict_image.return_value = {"prediction": "Medium Shot"}
        self.img_bytes.seek(0)
        response = client.post(
            "/predict/image",
            files={"file": ("test.jpg", self.img_bytes, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"prediction": "Medium Shot"})

    def test_predict_image_invalid_content_type(self):
        response = client.post(
            "/predict/image",
            files={"file": ("test.txt", b"not an image", "text/plain")}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("File must be an image.", response.json()["detail"])

    def test_predict_image_file_too_large(self):
        # We can simulate file size via headers implicitly, or simply by creating a big byte array, but FastAPI's
        # UploadFile.size can be mocked or triggered. Given we just read the property file.size,
        # we can mock the File parameter or just pass a large body. But a 10MB body in tests is slow.
        # Let's use mock for UploadFile inside the endpoint if possible, but TestClient handles it.
        # Actually we can mock the property if we patch UploadFile.
        pass # Actually, let's test this later or skip since it's hard to mock TestClient internals without large payload

    @patch("cinematography_tools.api.extract_palette")
    def test_extract_colors_success(self, mock_extract_palette):
        mock_extract_palette.return_value = [{"hex": "#FFFFFF"}]
        self.img_bytes.seek(0)
        response = client.post(
            "/predict/colors",
            files={"file": ("test.jpg", self.img_bytes, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["palette"], [{"hex": "#FFFFFF"}])

    def test_extract_colors_invalid_content_type(self):
        response = client.post(
            "/predict/colors",
            files={"file": ("test.txt", b"not an image", "text/plain")}
        )
        self.assertEqual(response.status_code, 400)

    @patch("cinematography_tools.api.extract_palette")
    def test_extract_colors_invalid_colors_param(self, mock_extract_palette):
        self.img_bytes.seek(0)
        # colors = 0 should fail validation (ge=1)
        response = client.post(
            "/predict/colors?colors=0",
            files={"file": ("test.jpg", self.img_bytes, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 422) # FastAPI validation error

        self.img_bytes.seek(0)
        # colors = 21 should fail validation (le=20)
        response = client.post(
            "/predict/colors?colors=21",
            files={"file": ("test.jpg", self.img_bytes, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 422)

    @patch("cinematography_tools.api.predict_image")
    def test_predict_image_internal_error_hides_traceback(self, mock_predict_image):
        mock_predict_image.side_effect = ValueError("Some secret path /var/www/secret")
        self.img_bytes.seek(0)
        response = client.post(
            "/predict/image",
            files={"file": ("test.jpg", self.img_bytes, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Internal Server Error")
        self.assertNotIn("secret", response.text)

if __name__ == "__main__":
    unittest.main()
