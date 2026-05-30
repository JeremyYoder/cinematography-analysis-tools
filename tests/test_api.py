import unittest
import io
from unittest.mock import patch, MagicMock
import sys

from fastapi.testclient import TestClient
from PIL import Image

# Import api to configure TestClient
from cinematography_tools.api import app

class TestAPI(unittest.TestCase):
    def setUp(self):
        # We patch `load_model` to return a dummy model to speed up tests, otherwise TestClient loads real model on startup
        self.patcher = patch('cinematography_tools.api.load_model')
        self.mock_load_model = self.patcher.start()
        self.mock_load_model.return_value = (MagicMock(), None)

        # TestClient triggers startup events. However, TestClient(app) doesn't run startup events unless used in a with block
        self.client = TestClient(app)

    def tearDown(self):
        self.patcher.stop()

    def test_read_root(self):
        # TestClient needs a `with` block to trigger the `on_event("startup")`
        with TestClient(app) as client:
            response = client.get("/")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"status": "online", "model_loaded": True})

    @patch('cinematography_tools.api.predict_image')
    def test_predict_image(self, mock_predict_image):
        mock_predict_image.return_value = {"shot_type": "LS", "confidence": 99.0}

        # Create a tiny valid image
        img = Image.new('RGB', (10, 10))
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)

        with TestClient(app) as client:
            response = client.post(
                "/predict/image",
                files={"file": ("test.png", img_byte_arr, "image/png")}
            )

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"shot_type": "LS", "confidence": 99.0})

    @patch('cinematography_tools.api.extract_palette')
    def test_extract_colors(self, mock_extract_palette):
        mock_extract_palette.return_value = [{"hex": "#000000"}]

        # Create a tiny valid image
        img = Image.new('RGB', (10, 10))
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)

        with TestClient(app) as client:
            response = client.post(
                "/predict/colors",
                files={"file": ("test.png", img_byte_arr, "image/png")}
            )

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"file": "api-upload", "palette": [{"hex": "#000000"}]})

    def test_invalid_file_type(self):
        with TestClient(app) as client:
            response = client.post(
                "/predict/image",
                files={"file": ("test.txt", b"not an image", "text/plain")}
            )

            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["detail"], "File must be an image.")

if __name__ == "__main__":
    unittest.main()
