import pytest
from fastapi.testclient import TestClient
from cinematography_tools.api import app, startup_event
import io
from PIL import Image

client = TestClient(app)

@pytest.mark.asyncio
async def test_startup():
    await startup_event()

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "online", "model_loaded": True}

def test_predict_image_invalid_type():
    response = client.post(
        "/predict/image",
        files={"file": ("test.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 400

def test_predict_colors_invalid_type():
    response = client.post(
        "/predict/colors",
        files={"file": ("test.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 400
