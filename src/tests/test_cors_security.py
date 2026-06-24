import os
import sys
from unittest.mock import MagicMock
sys.modules['cinematography_tools.model'] = MagicMock()
sys.modules['cinematography_tools.predict'] = MagicMock()
sys.modules['cinematography_tools.color'] = MagicMock()

import importlib
import cinematography_tools.api as api

from fastapi.testclient import TestClient

def test_cors_default():
    if "CORS_ORIGINS" in os.environ:
        del os.environ["CORS_ORIGINS"]
    importlib.reload(api)
    client = TestClient(api.app)
    response = client.options("/", headers={"Origin": "https://attacker.com", "Access-Control-Request-Method": "GET"})
    assert response.headers.get("access-control-allow-origin") == "*"
    print("Default CORS pass")

def test_cors_restricted():
    os.environ["CORS_ORIGINS"] = "https://trusted.com, http://localhost:8080"
    importlib.reload(api)
    client = TestClient(api.app)

    # Should allow trusted
    response = client.options("/", headers={"Origin": "https://trusted.com", "Access-Control-Request-Method": "GET"})
    assert response.headers.get("access-control-allow-origin") == "https://trusted.com"

    # Should block attacker
    response = client.options("/", headers={"Origin": "https://attacker.com", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in response.headers or response.headers.get("access-control-allow-origin") != "https://attacker.com"
    print("Restricted CORS pass")
