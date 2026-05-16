import unittest
from fastapi.testclient import TestClient
from cinematography_tools.api import app

class TestAPILimits(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_colors_parameter_validation(self):
        # 5 is valid
        res = self.client.post("/predict/colors?colors=5", files={"file": ("test.jpg", b"fake image", "image/jpeg")})
        # Should return 500 since image processing fails on fake image byte, but not 422
        self.assertNotEqual(res.status_code, 422)

        # 0 is invalid (ge=1)
        res_invalid = self.client.post("/predict/colors?colors=0", files={"file": ("test.jpg", b"fake image", "image/jpeg")})
        self.assertEqual(res_invalid.status_code, 422)

        # 21 is invalid (le=20)
        res_invalid2 = self.client.post("/predict/colors?colors=21", files={"file": ("test.jpg", b"fake image", "image/jpeg")})
        self.assertEqual(res_invalid2.status_code, 422)
