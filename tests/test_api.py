import io
import pytest
from fastapi.testclient import TestClient
from cinematography_tools.api import app
from PIL import Image

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"

def test_predict_colors():
    image = Image.new('RGB', (10, 10))
    # Make sure we have 2 distinct colors
    pixels = image.load()
    for i in range(5):
        for j in range(10):
            pixels[i, j] = (255, 0, 0)
    for i in range(5, 10):
        for j in range(10):
            pixels[i, j] = (0, 255, 0)

    io_obj = io.BytesIO()
    image.save(io_obj, format='PNG')
    io_obj.seek(0)

    response = client.post(
        "/predict/colors",
        params={"colors": 2},
        files={"file": ("test.png", io_obj, "image/png")}
    )
    assert response.status_code == 200
    data = response.json()
    assert "palette" in data
    assert len(data["palette"]) == 2

    # Check that red is dominant
    hex_colors = [p['hex'] for p in data["palette"]]
    assert any(c.startswith('#ff') or c.startswith('#fe') or c.startswith('#fd') for c in hex_colors)

def test_predict_colors_invalid_file():
    response = client.post(
        "/predict/colors",
        files={"file": ("test.txt", b"hello world", "text/plain")}
    )
    assert response.status_code == 400
