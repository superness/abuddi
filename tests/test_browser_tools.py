import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tools import _browser_request, _cap, BROWSER_RESULT_CAP

import socket as _socket


def _free_port():
    with _socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _StubHandler(BaseHTTPRequestHandler):
    def _respond(self):
        length = int(self.headers.get("Content-Length", 0))
        if length:
            self.rfile.read(length)
        status, payload = self.server.routes.get(self.path, (404, {"error": "not found"}))
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _respond
    do_POST = _respond

    def log_message(self, *args):
        pass


@pytest.fixture
def stub():
    server = HTTPServer(("127.0.0.1", 0), _StubHandler)
    server.routes = {}
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield server, server.server_address[1]
    finally:
        server.shutdown()


def test_browser_request_ok(stub):
    server, port = stub
    server.routes["/browser/url"] = (200, {"url": "https://x.com"})
    ok, data, err = _browser_request(port, "GET", "/browser/url")
    assert ok is True and err is None
    assert data["url"] == "https://x.com"


def test_browser_request_missing_port():
    ok, data, err = _browser_request(0, "GET", "/browser/url")
    assert ok is False
    assert "no integrated browser" in err


def test_browser_request_http_error(stub):
    server, port = stub
    server.routes["/browser/navigate"] = (500, {"error": "boom"})
    ok, data, err = _browser_request(port, "POST", "/browser/navigate", {"url": "x"})
    assert ok is False
    assert "500" in err


def test_browser_request_connection_refused():
    # A freed ephemeral port: nothing is listening, so the OS refuses immediately
    # (rather than timing out, which a reserved port like 1 can do on Windows).
    port = _free_port()
    ok, data, err = _browser_request(port, "GET", "/browser/url")
    assert ok is False
    assert err  # an error message is returned, not an exception


def test_browser_request_surfaces_js_error(stub):
    server, port = stub
    server.routes["/browser/execute"] = (200, {"error": "ReferenceError: foo"})
    ok, data, err = _browser_request(port, "POST", "/browser/execute", {"code": "foo"})
    assert ok is False
    assert "ReferenceError" in err


def test_cap_under_limit():
    assert _cap("short") == "short"


def test_cap_over_limit():
    big = "a" * (BROWSER_RESULT_CAP + 500)
    out = _cap(big)
    assert out.startswith("a" * BROWSER_RESULT_CAP)
    assert "truncated" in out
    assert "+500" in out


from tools import (
    browser_open, browser_navigate, browser_execute,
    browser_url, browser_logs, browser_logs_clear,
    TOOLS, TOOL_SCHEMAS,
)


def test_browser_navigate_returns_ok(stub):
    server, port = stub
    server.routes["/browser/navigate"] = (200, {"ok": True})
    assert browser_navigate("https://x.com", _browser_port=port) == "ok"


def test_browser_open_returns_ok(stub):
    server, port = stub
    server.routes["/browser/open"] = (200, {"ok": True})
    assert browser_open(_browser_port=port) == "ok"


def test_browser_execute_returns_result(stub):
    server, port = stub
    server.routes["/browser/execute"] = (200, {"ok": True, "result": "hello page"})
    assert browser_execute("document.body.innerText", _browser_port=port) == "hello page"


def test_browser_execute_caps_large_result(stub):
    server, port = stub
    server.routes["/browser/execute"] = (200, {"ok": True, "result": "z" * 25000})
    out = browser_execute("x", _browser_port=port)
    assert "truncated" in out and len(out) < 25000


def test_browser_url_returns_url(stub):
    server, port = stub
    server.routes["/browser/url"] = (200, {"url": "https://x.com/p"})
    assert browser_url(_browser_port=port) == "https://x.com/p"


def test_browser_logs_returns_buffer(stub):
    server, port = stub
    server.routes["/browser/logs"] = (200, {"logs": ["a", "b"]})
    assert "a" in browser_logs(_browser_port=port)


def test_browser_logs_clear_returns_ok(stub):
    server, port = stub
    server.routes["/browser/logs/clear"] = (200, {"ok": True})
    assert browser_logs_clear(_browser_port=port) == "ok"


def test_browser_tools_registered():
    for name in ("browser_open", "browser_navigate", "browser_execute",
                 "browser_url", "browser_logs", "browser_logs_clear"):
        assert name in TOOLS


def test_browser_schemas_hide_internal_port():
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert "browser_navigate" in names
    for s in TOOL_SCHEMAS:
        props = s["function"]["parameters"]["properties"]
        assert "_browser_port" not in props
