import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cinematography_tools.api import app, startup_event

client = TestClient(app)

@pytest.fixture(autouse=True, scope="module")
def setup_api():
    import asyncio
    asyncio.run(startup_event())

def create_test_image():
    """Create a minimal valid image byte stream to avoid PIL UnidentifiedImageError."""
    img = Image.new('RGB', (10, 10), color=(73, 109, 137))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    return img_byte_arr

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["model_loaded"] is True

def test_predict_image_success():
    img_bytes = create_test_image()
    files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
    response = client.post("/predict/image", files=files)
    assert response.status_code == 200
    data = response.json()
    assert "shot_type" in data
    assert "confidence" in data
    assert "all_predictions" in data

def test_predict_image_invalid_type():
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    response = client.post("/predict/image", files=files)
    assert response.status_code == 400
    assert response.json()["detail"] == "File must be an image."

def test_predict_colors_success():
    img_bytes = create_test_image()
    files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
    response = client.post("/predict/colors?colors=3", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["file"] == "api-upload"
    assert "palette" in data
    assert len(data["palette"]) <= 3

def test_predict_colors_invalid_type():
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    response = client.post("/predict/colors", files=files)
    assert response.status_code == 400
    assert response.json()["detail"] == "File must be an image."
