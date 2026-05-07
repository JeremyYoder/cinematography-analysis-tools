import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from src.cinematography_tools.api import app, startup_event
from unittest.mock import patch, MagicMock

client = TestClient(app)

@pytest.fixture
def test_image():
    # Create a minimal valid image byte stream
    img = Image.new('RGB', (10, 10), color='red')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    return img_byte_arr.read()

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "online", "model_loaded": False}

@patch("src.cinematography_tools.api.predict_image")
@patch("src.cinematography_tools.api.model")
def test_predict_image(mock_model, mock_predict_image, test_image):
    mock_predict_image.return_value = {
        "shot_type": "MS",
        "confidence": 95.5,
        "all_predictions": {},
        "file": "in-memory"
    }

    files = {'file': ('test.jpg', test_image, 'image/jpeg')}
    response = client.post("/predict/image", files=files)

    assert response.status_code == 200
    assert response.json()["shot_type"] == "MS"

def test_predict_image_invalid_content_type():
    files = {'file': ('test.txt', b'not an image', 'text/plain')}
    response = client.post("/predict/image", files=files)

    assert response.status_code == 400
    assert "File must be an image" in response.json()["detail"]

@patch("src.cinematography_tools.api.extract_palette")
def test_extract_colors(mock_extract_palette, test_image):
    mock_extract_palette.return_value = [
        {"rgb": [255, 0, 0], "percentage": 100.0, "hex": "#ff0000", "lab": [53.24, 80.09, 67.2]}
    ]

    files = {'file': ('test.jpg', test_image, 'image/jpeg')}
    response = client.post("/predict/colors?colors=3", files=files)

    assert response.status_code == 200
    data = response.json()
    assert data["file"] == "api-upload"
    assert len(data["palette"]) == 1
    assert data["palette"][0]["hex"] == "#ff0000"

def test_extract_colors_invalid_content_type():
    files = {'file': ('test.txt', b'not an image', 'text/plain')}
    response = client.post("/predict/colors", files=files)

    assert response.status_code == 400
    assert "File must be an image" in response.json()["detail"]

@pytest.mark.asyncio
async def test_startup_event():
    with patch("src.cinematography_tools.api.load_model") as mock_load_model:
        mock_load_model.return_value = (MagicMock(), None)
        await startup_event()
        mock_load_model.assert_called_once()
