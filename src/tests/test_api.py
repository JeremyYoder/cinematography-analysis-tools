import sys
import types
from unittest.mock import MagicMock, patch

# Mock heavy global dependencies correctly
mock_torch = MagicMock()
mock_torch_nn = MagicMock()
mock_torch_nn.Module = object
mock_torch.nn = mock_torch_nn

sys.modules['torch'] = mock_torch
sys.modules['torch.nn'] = mock_torch_nn

mock_torchvision = MagicMock()
mock_torchvision_models = MagicMock()
mock_torchvision.models = mock_torchvision_models

sys.modules['torchvision'] = mock_torchvision
sys.modules['torchvision.models'] = mock_torchvision_models
sys.modules['torchvision.transforms'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['sklearn'] = MagicMock()
sys.modules['sklearn.cluster'] = MagicMock()
sys.modules['matplotlib'] = MagicMock()
sys.modules['matplotlib.pyplot'] = MagicMock()
sys.modules['cv2'] = MagicMock()

import io
from fastapi.testclient import TestClient
from PIL import Image
from cinematography_tools.api import app
from fastapi import HTTPException

client = TestClient(app)

def create_test_image(size=(10, 10), color="blue", image_format="JPEG"):
    image = Image.new("RGB", size, color=color)
    image_bytes = io.BytesIO()
    image.save(image_bytes, format=image_format)
    image_bytes.seek(0)
    return image_bytes

def test_api_predict_image_success():
    image_bytes = create_test_image()
    with patch('cinematography_tools.api.predict_image', return_value={"label": "Medium Shot", "confidence": 0.95}):
        response = client.post(
            "/predict/image",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")}
        )
    assert response.status_code == 200
    assert response.json() == {"label": "Medium Shot", "confidence": 0.95}

def test_api_predict_colors_success():
    image_bytes = create_test_image()
    with patch('cinematography_tools.api.extract_palette', return_value=[{"hex": "#0000ff", "percentage": 100.0}]):
        response = client.post(
            "/predict/colors",
            params={"colors": 5},
            files={"file": ("test.jpg", image_bytes, "image/jpeg")}
        )
    assert response.status_code == 200
    assert response.json() == {"file": "api-upload", "palette": [{"hex": "#0000ff", "percentage": 100.0}]}

def test_api_predict_image_invalid_content_type():
    response = client.post(
        "/predict/image",
        files={"file": ("test.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 400
    assert "File must be an image" in response.json()["detail"]

def test_api_predict_image_file_too_large():
    image_bytes = create_test_image()

    with patch('cinematography_tools.api.getattr', return_value=10 * 1024 * 1024 + 1, create=True):
        response = client.post(
            "/predict/image",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")}
        )

    assert response.status_code == 400
    assert "exceeds maximum allowed size" in response.json()["detail"]

def test_api_predict_image_internal_error():
    image_bytes = create_test_image()
    with patch('cinematography_tools.api.predict_image', side_effect=Exception("Model failure")):
        response = client.post(
            "/predict/image",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")}
        )
    assert response.status_code == 500
    assert "Model failure" in response.json()["detail"]
