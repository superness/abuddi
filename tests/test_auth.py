"""Bearer-token auth + Origin rejection for the backend API (server._auth_guard)."""
import pytest
from fastapi.testclient import TestClient

import server
import tools

TOKEN = "s3cret-token"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "_AUTH_TOKEN", TOKEN)
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    # base_url sets the ASGI scope's server to ("127.0.0.1", 8123)
    return TestClient(server.app, base_url="http://127.0.0.1:8123")


def auth(tok=TOKEN):
    return {"Authorization": f"Bearer {tok}"}


def test_health_is_open(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "localllm-abuddi"
    assert body["auth"] is True
    assert "data_dir" not in body


def test_missing_token_is_401(client):
    assert client.get("/sessions").status_code == 401
    assert client.post("/sessions").status_code == 401
    assert client.post("/knowledge/learning", json={"text": "x"}).status_code == 401
    assert client.get("/auth/check").status_code == 401


def test_wrong_token_is_401(client):
    assert client.get("/sessions", headers=auth("nope")).status_code == 401
    assert client.get("/sessions", headers={"Authorization": TOKEN}).status_code == 401
    assert client.get("/sessions", headers={"Authorization": "Basic " + TOKEN}).status_code == 401


def test_valid_token_is_200(client):
    assert client.get("/sessions", headers=auth()).status_code == 200
    assert client.get("/auth/check", headers=auth()).json() == {"ok": True}


def test_foreign_origin_rejected_even_with_token(client):
    for origin in ("https://evil.example", "null", "http://127.0.0.1:9999", "http://evil.example:8123"):
        r = client.get("/sessions", headers={**auth(), "Origin": origin})
        assert r.status_code == 403, origin
    assert client.get("/health", headers={"Origin": "https://evil.example"}).status_code == 403


def test_same_origin_allowed_with_token(client):
    for origin in ("http://127.0.0.1:8123", "http://localhost:8123"):
        assert client.get("/sessions", headers={**auth(), "Origin": origin}).status_code == 200
    # same origin still needs the token
    assert client.get("/sessions", headers={"Origin": "http://127.0.0.1:8123"}).status_code == 401


def test_no_cors_headers(client):
    r = client.get("/health")
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}


def test_no_token_configured_means_open_but_origin_still_checked(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "_AUTH_TOKEN", None)
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    c = TestClient(server.app, base_url="http://127.0.0.1:8123")
    assert c.get("/sessions").status_code == 200
    assert c.get("/sessions", headers={"Origin": "https://evil.example"}).status_code == 403


def test_browser_token_registered_and_sent(monkeypatch):
    sent = {}

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok": true}'

    def fake_urlopen(req, timeout=0):
        sent["auth"] = req.get_header("Authorization")
        sent["ctype"] = req.get_header("Content-type")
        return _Resp()

    monkeypatch.setattr(tools.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(tools, "_BROWSER_TOKENS", {})
    tools.register_browser_token(4567, "btok")
    ok, _data, _err = tools._browser_request(4567, "POST", "/browser/open", {})
    assert ok and sent["auth"] == "Bearer btok" and sent["ctype"] == "application/json"
    ok, _data, _err = tools._browser_request(4568, "GET", "/browser/url")
    assert sent["auth"] is None
