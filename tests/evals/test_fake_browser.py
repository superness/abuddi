"""Fake Browser API (evals/fake_browser.py): the JS subset, auth, the
endpoint contract tools._browser_request expects, and the call log. No
backend, no network beyond 127.0.0.1."""
import json
import urllib.error
import urllib.request

import pytest

import tools
from evals.fake_browser import FakeBrowser, Page, UnsupportedJS, evaluate_js, normalize_url

HTML = ("<html><head><title>Quokka Ledger</title><script>var x='hidden';</script></head>"
        "<body><h1 id='top' class='hero big'>Hello <b>quokkas</b></h1>"
        "<p class='price'>$42.00</p><p>Second</p><a href='/x'>link</a></body></html>")


@pytest.fixture
def page():
    return Page("http://example.test/", {"html": HTML})


def test_normalize_url():
    assert normalize_url("HTTP://Example.TEST") == "http://example.test/"
    assert normalize_url("http://example.test/Path?q=1") == "http://example.test/Path?q=1"
    assert normalize_url("about:blank") == "about:blank"


def test_page_model_from_html(page):
    assert page.title == "Quokka Ledger"
    assert "Hello quokkas" in page.text and "$42.00" in page.text
    assert "hidden" not in page.text  # script/head content is not visible text


def test_page_model_from_title_and_text():
    p = Page("http://a.test/", {"title": "T", "text": "line one\nline two"})
    assert p.title == "T" and p.text == "line one\nline two"
    assert "<p>line one</p>" in p.html


def test_unknown_url_is_a_404_page():
    p = Page("http://nowhere.test/", None)
    assert not p.found and p.title == "Page not found" and "404" in p.text


@pytest.mark.parametrize("code,want", [
    ("document.title", "Quokka Ledger"),
    ("return document.title;", "Quokka Ledger"),
    ("(document.title)", "Quokka Ledger"),
    ("window.document.title", "Quokka Ledger"),
    ("location.href", "http://example.test/"),
    ("window.location.href", "http://example.test/"),
    ("document.URL", "http://example.test/"),
    ("document.readyState", "complete"),
    ("document.querySelector('h1').innerText", "Hello quokkas"),
    ("document.querySelector(\"p.price\").textContent", "$42.00"),
    ("document.querySelector('.hero.big')?.innerText", "Hello quokkas"),
    ("document.getElementById('top').innerText", "Hello quokkas"),
    ("document.querySelectorAll('p').length", 2),
    ("document.title.length", 13),
    ("document.body.innerText.slice(0, 5)", "Hello"),
    ("document.body.innerText.substring(0, 5).trim()", "Hello"),
    ("(() => document.title)()", "Quokka Ledger"),
    ("(() => { return document.title; })()", "Quokka Ledger"),
    ("(function(){ return document.title; })()", "Quokka Ledger"),
    ("document.body ? document.body.innerText.slice(0,5) : null", "Hello"),
    ("document.querySelector('h1')?.innerText || ''", "Hello quokkas"),
    ("'' || document.title", "Quokka Ledger"),
    ("null ?? 'x'", "x"),
    ("document.title && location.href", "http://example.test/"),
    ("document.title === 'x' ? 1 : 2", 2),
    ("document.querySelector('h2') ? document.querySelector('h2').innerText : null", None),
    ("document.querySelector('h1') ? document.querySelector('h1').innerText : null", "Hello quokkas"),
    ("document.getElementById('top')", "[object HTMLH1Element]"),
])
def test_evaluate_js_supported(page, code, want):
    assert evaluate_js(code, page) == want


def test_evaluate_js_object_and_json(page):
    assert evaluate_js("({title: document.title, url: location.href})", page) == {
        "title": "Quokka Ledger", "url": "http://example.test/"}
    out = evaluate_js("JSON.stringify({t: document.title, n: [1, 'a']})", page)
    assert json.loads(out) == {"t": "Quokka Ledger", "n": [1, "a"]}


@pytest.mark.parametrize("code", [
    "fetch('http://evil.test/')",
    "document.title = 'x'",
    "const t = document.title; t",
    "(() => { const a = 1; return a; })()",
    "document.querySelector('div > p').innerText",
    "require('child_process')",
    "eval('1+1')",
    "{title}",
    "",
])
def test_evaluate_js_unsupported_is_an_error(page, code):
    with pytest.raises(UnsupportedJS):
        evaluate_js(code, page)


def test_missing_element_is_a_null_error(page):
    with pytest.raises(UnsupportedJS, match="null"):
        evaluate_js("document.querySelector('#nope').innerText", page)


def test_location_assignment_navigates(page):
    seen = []
    assert evaluate_js("location.href = 'http://b.test/'", page, seen.append) == "http://b.test/"
    assert seen == ["http://b.test/"]


# ── handler contract (no sockets) ──────────────────────────────────────────

def _h(fb, method, path, body=None, token=True, origin=False, ctype=True):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {fb.token if token is True else token}"
    if origin:
        headers["Origin"] = "http://evil.test"
    if method == "POST" and ctype:
        headers["Content-Type"] = "application/json"
    return fb.handle(method, path, headers, json.dumps(body).encode() if body is not None else b"")


def test_auth_origin_and_content_type():
    fb = FakeBrowser()
    assert _h(fb, "GET", "/browser/url", token=False)[0] == 401
    assert _h(fb, "GET", "/browser/url", token="wrong")[0] == 401
    assert _h(fb, "GET", "/browser/url", origin=True)[0] == 403
    assert _h(fb, "POST", "/browser/open", {}, ctype=False)[0] == 415
    assert _h(fb, "GET", "/browser/nope")[0] == 404
    assert [c["authorized"] for c in fb.calls] == [False, False, False, True, True]


def test_navigate_execute_logs_flow():
    fb = FakeBrowser(pages={"http://example.test": {"title": "Ex", "text": "body", "logs": ["hi"]}})
    assert _h(fb, "POST", "/browser/open", {}) == (200, {"ok": True})
    assert fb.current.url == "about:blank"
    assert _h(fb, "POST", "/browser/navigate", {"url": "HTTP://EXAMPLE.test"}) == (200, {"ok": True})
    assert _h(fb, "GET", "/browser/url") == (200, {"url": "http://example.test/"})
    assert _h(fb, "POST", "/browser/execute", {"code": "document.title"}) == (200, {"ok": True, "result": "Ex"})
    st, r = _h(fb, "POST", "/browser/execute", {"code": "fetch('x')"})
    assert st == 200 and r["ok"] is False and "only evaluates" in r["error"]
    assert _h(fb, "GET", "/browser/logs") == (200, {"logs": ["hi"]})
    assert _h(fb, "POST", "/browser/logs/clear", {}) == (200, {"ok": True})
    assert _h(fb, "GET", "/browser/logs") == (200, {"logs": []})
    st, r = _h(fb, "POST", "/browser/screenshot", {"path": "../../evil.png"})
    assert r["ok"] and r["path"].startswith("<fake-browser>/") and ".." not in r["path"]
    assert _h(fb, "POST", "/browser/navigate", {})[1] == {"error": "url is required"}
    nav = [c for c in fb.calls if c["path"] == "/browser/navigate"][0]
    assert nav["body"] == {"url": "HTTP://EXAMPLE.test"} and nav["url_after"] == "http://example.test/"


def test_open_with_home_page():
    fb = FakeBrowser(pages={"http://home.test/": {"title": "Home"}}, home="http://home.test/")
    _h(fb, "POST", "/browser/open", {})
    assert fb.current.title == "Home"


# ── over real HTTP, through the product's own client code ──────────────────

def test_product_browser_tools_against_fake_server():
    with FakeBrowser(pages={"http://example.test/": {"title": "Quokka Ledger", "text": "Price: 7"}}) as fb:
        tools.register_browser_token(fb.port, fb.token)
        assert tools.browser_open(_browser_port=fb.port) == "ok"
        assert tools.browser_navigate("http://example.test/", _browser_port=fb.port) == "ok"
        assert tools.browser_execute("document.title", _browser_port=fb.port) == "Quokka Ledger"
        assert tools.browser_url(_browser_port=fb.port) == "http://example.test/"
        assert tools.browser_execute("fetch('x')", _browser_port=fb.port).startswith("Error: ")
        assert tools.browser_logs(_browser_port=fb.port) == "[]"
        assert tools.browser_screenshot(_browser_port=fb.port).startswith("screenshot saved to <fake-browser>/")
        assert [c["path"] for c in fb.calls][:3] == ["/browser/open", "/browser/navigate", "/browser/execute"]
        assert all(c["authorized"] for c in fb.calls)
        # a request without the token is refused
        req = urllib.request.Request(f"http://127.0.0.1:{fb.port}/browser/url")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 401
    assert fb.port is None  # stopped
