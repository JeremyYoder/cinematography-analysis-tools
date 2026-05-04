import pytest
from fastapi.testclient import TestClient
from src.cinematography_tools.api import app
import io
import PIL.Image

client = TestClient(app)

def test_api_predict_image_size_limit():
    large_content = b"0" * (11 * 1024 * 1024)  # 11MB
    response = client.post("/predict/image", files={"file": ("test.jpg", large_content, "image/jpeg")})
    assert response.status_code == 413
    assert response.json()["detail"] == "File size exceeds the 10MB limit."

def test_api_extract_colors_dos():
    response = client.post("/predict/colors?colors=1000", files={"file": ("test.jpg", b"fake", "image/jpeg")})
    assert response.status_code == 422 # Validation error from Query(ge=1, le=20)

def test_api_predict_image_exception_handling():
    # Sending fake bytes that are not a valid image
    response = client.post("/predict/image", files={"file": ("test.jpg", b"fake", "image/jpeg")})
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal Server Error"

def test_api_extract_colors_exception_handling():
    # Sending fake bytes that are not a valid image
    response = client.post("/predict/colors", files={"file": ("test.jpg", b"fake", "image/jpeg")})
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal Server Error"
