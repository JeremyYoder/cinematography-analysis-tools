from fastapi.testclient import TestClient
import io
import sys

from cinematography_tools.api import app

client = TestClient(app)

def test_api_error_leakage():
    # Simulate a bad image that causes an exception
    response = client.post("/predict/image", files={"file": ("test.jpg", b"bad image data", "image/jpeg")})
    assert response.status_code == 500
    # Before the patch, this would return the exception string.
    # After the patch, it should return a generic message.
    assert response.json()["detail"] == "Internal server error processing request."
