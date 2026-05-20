import pytest
import io
from fastapi.testclient import TestClient
from PIL import Image
from unittest.mock import patch, MagicMock

from cinematography_tools.api import app, startup_event

client = TestClient(app)

@pytest.fixture(autouse=True)
def init_app():
    import asyncio
    asyncio.run(startup_event())
    yield

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"
    assert response.json()["model_loaded"] is True

@patch("cinematography_tools.api.predict_image")
def test_api_predict_image(mock_predict):
    mock_predict.return_value = {
        "shot_type": "CU",
        "confidence": 0.95,
        "all_predictions": {"CU": 0.95, "MS": 0.05},
        "file": "in-memory"
    }

    # Create a valid minimal image byte stream
    img = Image.new('RGB', (10, 10))
    io_obj = io.BytesIO()
    img.save(io_obj, format='JPEG')
    io_obj.seek(0)

    response = client.post(
        "/predict/image",
        files={"file": ("test.jpg", io_obj, "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.json()["shot_type"] == "CU"
    mock_predict.assert_called_once()

def test_api_predict_image_invalid_file():
    response = client.post(
        "/predict/image",
        files={"file": ("test.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400
    assert "must be an image" in response.json()["detail"]

@patch("cinematography_tools.api.extract_palette")
def test_api_extract_colors(mock_extract):
    mock_extract.return_value = [
        {"rgb": (255, 0, 0), "hex": "#ff0000", "percentage": 50.0},
        {"rgb": (0, 255, 0), "hex": "#00ff00", "percentage": 50.0}
    ]

    # Create a valid minimal image byte stream
    img = Image.new('RGB', (10, 10))
    io_obj = io.BytesIO()
    img.save(io_obj, format='JPEG')
    io_obj.seek(0)

    response = client.post(
        "/predict/colors?colors=2",
        files={"file": ("test.jpg", io_obj, "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.json()["file"] == "api-upload"
    assert len(response.json()["palette"]) == 2
    mock_extract.assert_called_once()

def test_api_extract_colors_invalid_file():
    response = client.post(
        "/predict/colors",
        files={"file": ("test.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400
    assert "must be an image" in response.json()["detail"]
