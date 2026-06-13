import os
import sys
from unittest.mock import patch

# Mock out fastai heavy dependencies before loading API
sys.modules['fastai'] = __import__('unittest.mock').mock.MagicMock()

with patch.dict(os.environ, {"CORS_ALLOWED_ORIGINS": "https://trusted.com"}):
    from cinematography_tools.api import app
    from fastapi.testclient import TestClient

client = TestClient(app)

def test_cors_allowed():
    response = client.options("/", headers={"Origin": "https://trusted.com", "Access-Control-Request-Method": "GET"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "https://trusted.com"

def test_cors_blocked():
    response = client.options("/", headers={"Origin": "https://evil.com", "Access-Control-Request-Method": "GET"})
    assert response.headers.get("access-control-allow-origin") != "https://evil.com"

def test_file_size_limit():
    large_content = b"0" * (10 * 1024 * 1024 + 1)
    response = client.post("/predict/image", files={"file": ("large.jpg", large_content, "image/jpeg")})
    assert response.status_code == 413
    assert "too large" in response.text.lower()

@patch("cinematography_tools.api.predict_image")
def test_secure_error_handling(mock_predict):
    mock_predict.side_effect = Exception("Super secret database error")
    response = client.post("/predict/image", files={"file": ("test.jpg", b"123", "image/jpeg")})
    assert response.status_code == 500
    assert "Internal server error" in response.text
    assert "secret" not in response.text
