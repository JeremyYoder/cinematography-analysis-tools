import unittest
import io
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from cinematography_tools.api import app

class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    @patch('cinematography_tools.api.predict_image')
    @patch('cinematography_tools.api.Image.open')
    def test_predict_image_success(self, mock_image_open, mock_predict_image):
        mock_predict_image.return_value = {"prediction": "Medium Shot"}
        mock_image_open.return_value.convert.return_value = MagicMock()

        response = self.client.post(
            "/predict/image",
            files={"file": ("test.jpg", b"fake_image_data", "image/jpeg")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"prediction": "Medium Shot"})

    def test_predict_image_wrong_type(self):
        response = self.client.post(
            "/predict/image",
            files={"file": ("test.txt", b"plain text", "text/plain")}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("File must be an image", response.json()["detail"])

    def test_predict_image_too_large(self):
        # Generate an 11MB file
        large_data = b"0" * (11 * 1024 * 1024)
        response = self.client.post(
            "/predict/image",
            files={"file": ("test.jpg", large_data, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 413)

    @patch('cinematography_tools.api.Image.open')
    def test_predict_image_internal_error(self, mock_image_open):
        mock_image_open.side_effect = Exception("Secret Internal Error Path")

        response = self.client.post(
            "/predict/image",
            files={"file": ("test.jpg", b"fake_image_data", "image/jpeg")}
        )
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Internal Server Error")
        self.assertNotIn("Secret Internal Error Path", response.json()["detail"])

    @patch('cinematography_tools.api.extract_palette')
    @patch('cinematography_tools.api.Image.open')
    def test_predict_colors_success(self, mock_image_open, mock_extract_palette):
        mock_extract_palette.return_value = [{"hex": "#FFFFFF", "percentage": 100}]
        mock_image_open.return_value.convert.return_value = MagicMock()

        response = self.client.post(
            "/predict/colors?colors=5",
            files={"file": ("test.jpg", b"fake_image_data", "image/jpeg")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["palette"], [{"hex": "#FFFFFF", "percentage": 100}])

    def test_predict_colors_out_of_bounds(self):
        response = self.client.post(
            "/predict/colors?colors=100",
            files={"file": ("test.jpg", b"fake_image_data", "image/jpeg")}
        )
        self.assertEqual(response.status_code, 422) # Unprocessable Entity due to validation error

if __name__ == '__main__':
    unittest.main()
