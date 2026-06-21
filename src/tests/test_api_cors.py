import os
import importlib
from unittest.mock import patch, MagicMock
import sys

# Mock external dependencies to avoid slow initialization and ModuleNotFoundErrors
sys.modules['torch'] = MagicMock()
sys.modules['torchvision'] = MagicMock()
sys.modules['torchvision.models'] = MagicMock()
sys.modules['PIL'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['sklearn'] = MagicMock()
sys.modules['sklearn.cluster'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['scipy'] = MagicMock()
sys.modules['cinematography_tools.model'] = MagicMock()
sys.modules['cinematography_tools.predict'] = MagicMock()
sys.modules['cinematography_tools.color'] = MagicMock()

import pytest
from fastapi.testclient import TestClient

def test_cors_restrictive():
    with patch.dict(os.environ, {"CORS_ORIGINS": "http://localhost:3000,https://example.com"}):
        import cinematography_tools.api as api
        importlib.reload(api)

        client = TestClient(api.app)

        # Test allowed origin
        response = client.options("/", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"

        # Test denied origin
        response = client.options("/", headers={"Origin": "http://evil.com", "Access-Control-Request-Method": "GET"})
        assert response.status_code == 400

def test_cors_default():
    with patch.dict(os.environ, {}, clear=True):
        import cinematography_tools.api as api
        importlib.reload(api)
        client = TestClient(api.app)
        response = client.options("/", headers={"Origin": "http://evil.com", "Access-Control-Request-Method": "GET"})
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "*"
