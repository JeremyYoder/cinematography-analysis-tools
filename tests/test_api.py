import io
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from cinematography_tools.api import app

client = TestClient(app)

def create_mock_image_file(size_bytes=100, content_type="image/jpeg"):
    # Create a valid minimal JPEG to avoid PIL UnidentifiedImageError during parsing
    import PIL.Image
    import io
    img = PIL.Image.new('RGB', (10, 10), color = 'red')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    valid_bytes = img_byte_arr.getvalue()

    if size_bytes > len(valid_bytes):
        # Pad with zeros after EOF marker to increase file size without breaking header
        padded_bytes = valid_bytes + b"0" * (size_bytes - len(valid_bytes))
    else:
        padded_bytes = valid_bytes

    return ("test.jpg", padded_bytes, content_type)

@patch("cinematography_tools.api.predict_image")
def test_predict_image_success(mock_predict):
    mock_predict.return_value = {"shot_type": "Medium Shot", "confidence": 0.9}

    file_data = create_mock_image_file()
    response = client.post("/predict/image", files={"file": file_data})

    assert response.status_code == 200
    assert response.json() == {"shot_type": "Medium Shot", "confidence": 0.9}

def test_predict_image_oversize_file():
    # 10MB + 1 byte
    oversize = (10 * 1024 * 1024) + 1
    file_data = create_mock_image_file(size_bytes=oversize)

    response = client.post("/predict/image", files={"file": file_data})

    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()

@patch("cinematography_tools.api.extract_palette")
def test_extract_colors_valid_range(mock_extract):
    mock_extract.return_value = [{"hex": "#FFFFFF", "percentage": 100.0}]

    file_data = create_mock_image_file()
    # Test valid colors query
    response = client.post("/predict/colors?colors=5", files={"file": file_data})

    assert response.status_code == 200
    assert response.json()["palette"] == [{"hex": "#FFFFFF", "percentage": 100.0}]

def test_extract_colors_out_of_range():
    file_data = create_mock_image_file()

    # Test colors > 20
    response = client.post("/predict/colors?colors=21", files={"file": file_data})
    assert response.status_code == 422

    # Test colors < 1
    response = client.post("/predict/colors?colors=0", files={"file": file_data})
    assert response.status_code == 422

@patch("cinematography_tools.api.predict_image")
def test_predict_image_internal_error_sanitization(mock_predict):
    mock_predict.side_effect = ValueError("Sensitive internal traceback details!")

    file_data = create_mock_image_file()
    response = client.post("/predict/image", files={"file": file_data})

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal Server Error"
    assert "Sensitive" not in response.text
