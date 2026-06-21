import json
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from server import app, ChatRequest

client = TestClient(app)


@pytest.fixture(autouse=True)
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    return tmp_path


def test_create_session():
    response = client.post("/sessions")
    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert "created_at" in data


def test_list_sessions_empty():
    response = client.get("/sessions")
    assert response.status_code == 200
    assert response.json() == []


def test_list_sessions_after_create():
    client.post("/sessions")
    client.post("/sessions")
    response = client.get("/sessions")
    assert len(response.json()) == 2


def test_get_session():
    created = client.post("/sessions").json()
    response = client.get(f"/sessions/{created['id']}")
    assert response.status_code == 200
    assert response.json()["id"] == created["id"]


def test_get_session_not_found():
    response = client.get("/sessions/nonexistent")
    assert response.status_code == 404


def test_delete_session():
    created = client.post("/sessions").json()
    response = client.delete(f"/sessions/{created['id']}")
    assert response.status_code == 200
    assert client.get(f"/sessions/{created['id']}").status_code == 404


def test_delete_session_not_found():
    response = client.delete("/sessions/nonexistent")
    assert response.status_code == 404


def test_get_history():
    created = client.post("/sessions").json()
    response = client.get(f"/sessions/{created['id']}/history")
    assert response.status_code == 200
    data = response.json()
    assert "history" in data
    assert data["history"][0]["role"] == "system"


def test_chat_session_not_found():
    response = client.post("/sessions/nonexistent/chat", json={"message": "hi"})
    assert response.status_code == 404


def test_create_session_with_backend_ollama():
    response = client.post("/sessions", json={"backend": "ollama"})
    assert response.status_code == 200
    assert response.json()["backend"] == "ollama"


def test_create_session_with_backend_deepseek(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    response = client.post("/sessions", json={"backend": "deepseek"})
    assert response.status_code == 200
    assert response.json()["backend"] == "deepseek"


def test_create_session_unknown_backend_returns_422():
    response = client.post("/sessions", json={"backend": "anthropic"})
    assert response.status_code == 422


def test_create_session_default_backend_is_ollama():
    response = client.post("/sessions", json={})
    assert response.status_code == 200
    assert response.json()["backend"] == "ollama"


def test_chat_returns_sse_stream():
    created = client.post("/sessions").json()

    async def mock_chat_session(session_id, message):
        yield {"event": "done", "data": {"full_response": "Hello!"}}

    with patch("engine.chat_session", side_effect=mock_chat_session):
        response = client.post(
            f"/sessions/{created['id']}/chat",
            json={"message": "hello"},
        )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "event: done" in response.text
    assert "Hello!" in response.text


def test_record_learning_route():
    response = client.post("/knowledge/learning", json={"text": "apis live at X"})
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_create_session_accepts_valid_model():
    r = client.post("/sessions", json={"backend": "abuddi-deepseek", "model": "deepseek-v4-pro"})
    assert r.status_code == 200
    assert r.json()["model"] == "deepseek-v4-pro"


def test_create_session_rejects_unknown_model():
    r = client.post("/sessions", json={"backend": "abuddi-deepseek", "model": "gpt-4"})
    assert r.status_code == 422


def test_chat_request_has_optional_browser_port():
    assert ChatRequest(message="hi").browser_port is None
    assert ChatRequest(message="hi", browser_port=63847).browser_port == 63847


from fastapi.testclient import TestClient as _TestClientSS
import server as _srv_ss
import engine as _eng_ss


def test_summaries_stream_endpoint(monkeypatch):
    async def fake_stream(owner="local"):
        yield {"session_id": "a", "text": "Title A"}
        yield {"session_id": "b", "text": "Title B"}
    monkeypatch.setattr(_eng_ss, "stream_session_summaries", fake_stream)
    client = _TestClientSS(_srv_ss.app)
    body = client.get("/sessions/summaries/stream").text
    assert "event: summary" in body
    assert '"session_id": "a"' in body and '"text": "Title A"' in body
    assert '"session_id": "b"' in body
