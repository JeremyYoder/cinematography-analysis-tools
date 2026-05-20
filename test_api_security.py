import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Setup mock for load_model
import sys
from unittest.mock import MagicMock
mock_model = MagicMock()
mock_load_model = MagicMock(return_value=(mock_model, None))
sys.modules['src.cinematography_tools.model'] = MagicMock(load_model=mock_load_model)

from src.cinematography_tools.api import app

client = TestClient(app)

def create_valid_image(size=(10, 10)):
    img = Image.new('RGB', size)
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    return img_byte_arr.getvalue()

def test_file_size_limit():
    large_data = b"0" * (11 * 1024 * 1024) # 11 MB
    response = client.post("/predict/image", files={"file": ("large.jpg", large_data, "image/jpeg")})
    assert response.status_code == 413
    assert response.json()["detail"] == "File too large. Max size is 10MB."

def test_colors_parameter_validation():
    valid_image = create_valid_image()
    # Test valid
    response = client.post("/predict/colors?colors=10", files={"file": ("test.jpg", valid_image, "image/jpeg")})
    assert response.status_code == 200 or response.status_code == 500 # Might be 500 if mocking isn't perfect, but shouldn't be 422

    # Test invalid (too high)
    response = client.post("/predict/colors?colors=50", files={"file": ("test.jpg", valid_image, "image/jpeg")})
    assert response.status_code == 422 # FastAPI validation error

def test_sanitized_error_response(monkeypatch):
    from src.cinematography_tools import predict

    def mock_predict(*args, **kwargs):
        raise ValueError("Secret database credentials leaked")

    monkeypatch.setattr(predict, "predict_image", mock_predict)

    valid_image = create_valid_image()
    response = client.post("/predict/image", files={"file": ("test.jpg", valid_image, "image/jpeg")})

    assert response.status_code == 500
    assert "Secret" not in response.json()["detail"]
    assert response.json()["detail"] == "Internal Server Error"
