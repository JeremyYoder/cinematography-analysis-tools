import sys
import unittest
from unittest.mock import MagicMock

# Mock torch dependencies before importing API
class TorchMock:
    pass
torch_mock = TorchMock()
torch_mock.Tensor = TorchMock

torch_mock.nn = MagicMock()
sys.modules['torch'] = torch_mock
sys.modules['torch.nn'] = torch_mock.nn
sys.modules['torchvision'] = MagicMock()
sys.modules['torchvision.transforms'] = MagicMock()
sys.modules['torchvision.models'] = MagicMock()
sys.modules['torchvision.models.resnet'] = MagicMock()

from fastapi.testclient import TestClient
from src.cinematography_tools.api import app

class TestApiSecurity(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

        # Create a dummy image for testing
        from PIL import Image
        import io
        img = Image.new('RGB', (100, 100), color = 'red')
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='PNG')
        self.img_bytes = img_byte_arr.getvalue()

    def test_colors_endpoint_dos_protection(self):
        # Test missing parameter (should use default 5 and return 200)
        response = self.client.post(
            "/predict/colors",
            files={"file": ("test.png", self.img_bytes, "image/png")}
        )
        self.assertEqual(response.status_code, 200)

        # Test valid parameter
        response = self.client.post(
            "/predict/colors?colors=10",
            files={"file": ("test.png", self.img_bytes, "image/png")}
        )
        self.assertEqual(response.status_code, 200)

        # Test invalid parameter (too high)
        response = self.client.post(
            "/predict/colors?colors=1000",
            files={"file": ("test.png", self.img_bytes, "image/png")}
        )
        self.assertEqual(response.status_code, 422)

        # Test invalid parameter (too low)
        response = self.client.post(
            "/predict/colors?colors=0",
            files={"file": ("test.png", self.img_bytes, "image/png")}
        )
        self.assertEqual(response.status_code, 422)

        # Test invalid parameter (negative)
        response = self.client.post(
            "/predict/colors?colors=-1",
            files={"file": ("test.png", self.img_bytes, "image/png")}
        )
        self.assertEqual(response.status_code, 422)

if __name__ == '__main__':
    unittest.main()
