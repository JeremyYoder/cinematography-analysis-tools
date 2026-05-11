import unittest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from cinematography_tools.api import app
import io
from PIL import Image

client = TestClient(app)

class TestAPI(unittest.TestCase):
    def test_read_root(self):
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("status", response.json())

    @patch('cinematography_tools.api.predict_image')
    def test_predict_image(self, mock_predict):
        mock_predict.return_value = {"shot_type": "LS", "confidence": 95.0}

        img = Image.new('RGB', (10, 10))
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()

        response = client.post(
            "/predict/image",
            files={"file": ("test.jpg", img_byte_arr, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["shot_type"], "LS")

    @patch('cinematography_tools.api.extract_palette')
    def test_extract_colors(self, mock_extract):
        mock_extract.return_value = [{"hex": "#ff0000"}]

        img = Image.new('RGB', (10, 10))
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()

        response = client.post(
            "/predict/colors",
            files={"file": ("test.jpg", img_byte_arr, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["palette"][0]["hex"], "#ff0000")

if __name__ == '__main__':
    unittest.main()
