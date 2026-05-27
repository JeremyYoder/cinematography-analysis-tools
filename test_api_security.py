import unittest
import io
import sys
from fastapi.testclient import TestClient

# Mock PyTorch and dependencies before importing the API
from unittest.mock import MagicMock
class TorchMock: pass
mock_torch = TorchMock()
mock_torch.nn = MagicMock()
mock_torch.Tensor = MagicMock()
mock_torch.device = MagicMock()
mock_torch.load = MagicMock()

sys.modules['torch'] = mock_torch
sys.modules['torch.nn'] = mock_torch.nn
sys.modules['torch.nn.functional'] = MagicMock()
sys.modules['torchvision'] = MagicMock()
sys.modules['torchvision.models'] = MagicMock()
sys.modules['torchvision.transforms'] = MagicMock()
sys.modules['matplotlib'] = MagicMock()
sys.modules['matplotlib.pyplot'] = MagicMock()

# Ensure we import from our src directory
sys.path.insert(0, "./src")

from cinematography_tools.api import app

class TestAPISecurity(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

        # Create a dummy image for testing
        from PIL import Image
        img = Image.new('RGB', (10, 10), color = 'red')
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        self.img_bytes = img_byte_arr.getvalue()

    def test_colors_parameter_validation_lower_bound(self):
        response = self.client.post(
            "/predict/colors?colors=0",
            files={"file": ("test.jpg", self.img_bytes, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 422)

    def test_colors_parameter_validation_upper_bound(self):
        response = self.client.post(
            "/predict/colors?colors=21",
            files={"file": ("test.jpg", self.img_bytes, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 422)

    def test_colors_parameter_validation_success(self):
        response = self.client.post(
            "/predict/colors?colors=5",
            files={"file": ("test.jpg", self.img_bytes, "image/jpeg")}
        )
        # Assuming the mocking of the palette extraction works and returns 200,
        # or at least it doesn't fail with 422
        self.assertIn(response.status_code, [200, 500]) # 500 if internal mock error, but not 422
        self.assertNotEqual(response.status_code, 422)

if __name__ == '__main__':
    unittest.main()
