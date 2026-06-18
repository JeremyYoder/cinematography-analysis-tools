import sys
from unittest.mock import MagicMock

mock_torch = MagicMock()
mock_torch.nn.Module = object
sys.modules['torch'] = mock_torch
sys.modules['torch.nn'] = MagicMock()
sys.modules['torchvision'] = MagicMock()
sys.modules['torchvision.models'] = MagicMock()
sys.modules['torchvision.transforms'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['sklearn'] = MagicMock()
sys.modules['sklearn.cluster'] = MagicMock()

import os
from fastapi.testclient import TestClient

def test_cors_default():
    # Because we want to test default, we make sure CORS_ORIGINS is not set
    if "CORS_ORIGINS" in os.environ:
        del os.environ["CORS_ORIGINS"]

    from cinematography_tools.api import app
    client = TestClient(app)
    response = client.options("/", headers={"Origin": "https://example.com", "Access-Control-Request-Method": "GET"})
    assert response.headers.get("access-control-allow-origin") == "*"


def test_cors_configured():
    import os
    os.environ["CORS_ORIGINS"] = "https://safe.com,https://test.com"

    # Reload app to apply env vars
    import importlib
    import cinematography_tools.api
    importlib.reload(cinematography_tools.api)
    from cinematography_tools.api import app

    client = TestClient(app)
    response = client.options("/", headers={"Origin": "https://safe.com", "Access-Control-Request-Method": "GET"})
    assert response.headers.get("access-control-allow-origin") == "https://safe.com"

    response = client.options("/", headers={"Origin": "https://unsafe.com", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in response.headers or response.headers.get("access-control-allow-origin") != "*"
