"""A scripted stand-in for DeepConsole's Browser API (main.js startBrowserApiServer).

The backend's browser_* tools call 127.0.0.1:<browser_port> with
``Authorization: Bearer <browser_token>``. For evals we run this server instead
of Electron: it never touches the network and never executes JavaScript. Pages
come from the scenario's ``browser:`` section:

    browser:
      home: about:blank                  # where POST /browser/open lands (no url)
      pages:
        "http://example.test/":
          title: "Quokka Ledger"
          text: "Visible body text (document.body.innerText)"
          html: "<html>...</html>"       # optional; built from title/text if absent
          logs: ["console line", ...]    # optional; appended to the log buffer on load

Endpoints mirror main.js: POST /browser/open {url?}, POST /browser/navigate
{url}, POST /browser/execute {code} -> {ok, result}, GET /browser/url,
GET /browser/logs, POST /browser/logs/clear, POST /browser/screenshot. Requests
with an Origin header are refused (403), a missing/wrong bearer token is 401,
and POSTs without a JSON content type are 415 -- like the real server.

``/browser/execute`` understands a small set of read-only expressions (see
``evaluate_js``); anything else returns a clear error instead of guessing.
Every request (authorized or not) is appended to ``calls``.
"""
from __future__ import annotations

import html as _html
import json
import re
import secrets
import threading
import time
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NOT_FOUND_TITLE = "Page not found"


class UnsupportedJS(Exception):
    pass


SUPPORTED_HINT = (
    "the eval fake browser only evaluates simple read-only expressions: document.title, "
    "document.body.innerText/textContent, document.documentElement.outerHTML, "
    "document.body.innerHTML, location.href / document.URL, document.readyState, "
    "document.querySelector('<tag|#id|.class>').innerText/textContent, "
    "document.getElementById('<id>').innerText, document.querySelectorAll('<sel>').length, "
    "JSON.stringify(...), .trim()/.slice()/.substring(), a ? b : c, ||, &&, ??, "
    "object/array literals of those, and location.href = '<url>'"
)


def normalize_url(url: str) -> str:
    u = (url or "").strip()
    m = re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)([^/?#]*)(.*)$", u)
    if m:
        u = m.group(1).lower() + m.group(2).lower() + m.group(3)
    if re.match(r"^[a-z]+://[^/]+$", u):
        u += "/"
    return u


# ── page model ────────────────────────────────────────────────────────────

class _Element:
    __slots__ = ("tag", "id", "classes", "parts")

    def __init__(self, tag, attrs):
        a = dict(attrs)
        self.tag = tag
        self.id = a.get("id") or ""
        self.classes = (a.get("class") or "").split()
        self.parts: list[str] = []

    @property
    def text(self) -> str:
        lines = (re.sub(r"[ \t]+", " ", ln).strip() for ln in "".join(self.parts).splitlines())
        return "\n".join(ln for ln in lines if ln)


class _Collector(HTMLParser):
    _VOID = {"br", "img", "hr", "meta", "link", "input", "source", "wbr", "area", "base", "col"}
    _SKIP = {"script", "style", "head", "title"}
    _BLOCK = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "tr", "table",
              "section", "article", "header", "footer", "main", "nav", "pre", "blockquote", "br"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.elements: list[_Element] = []
        self.stack: list[_Element] = []
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self._VOID:
            self.elements.append(_Element(tag, attrs))
            if tag == "br":
                for el in self.stack:
                    el.parts.append("\n")
            return
        el = _Element(tag, attrs)
        self.elements.append(el)
        self.stack.append(el)

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break
        if tag in self._BLOCK:
            for el in self.stack:
                el.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if any(e.tag in self._SKIP for e in self.stack):
            return
        for el in self.stack:
            el.parts.append(data)


class Page:
    def __init__(self, url: str, spec: dict | None):
        spec = spec or {}
        self.url = url
        self.found = bool(spec) or url == "about:blank"
        if not spec and url != "about:blank":
            spec = {"title": NOT_FOUND_TITLE, "text": f"404 Not Found: {url}"}
        self.title = str(spec.get("title", ""))
        text = spec.get("text")
        self.html = spec.get("html") or self._build_html(self.title, str(text or ""))
        parsed = _Collector()
        parsed.feed(self.html)
        self.elements = parsed.elements
        if not self.title and parsed.title:
            self.title = parsed.title.strip()
        body = next((e for e in self.elements if e.tag == "body"), None)
        self.text = str(text) if text is not None else (body.text if body else "")
        self.logs = list(spec.get("logs") or [])

    @staticmethod
    def _build_html(title: str, text: str) -> str:
        paras = "".join(f"<p>{_html.escape(line)}</p>" for line in text.splitlines() if line.strip())
        return (f"<html><head><title>{_html.escape(title)}</title></head>"
                f"<body>{paras}</body></html>")

    @property
    def body_html(self) -> str:
        m = re.search(r"<body[^>]*>(.*)</body>", self.html, re.DOTALL | re.IGNORECASE)
        return m.group(1) if m else self.html

    def select(self, selector: str) -> list[_Element]:
        sel = selector.strip()
        m = re.fullmatch(r"([a-zA-Z][a-zA-Z0-9]*)?(?:#([\w-]+))?((?:\.[\w-]+)*)", sel)
        if not sel or not m:
            raise UnsupportedJS(f"unsupported selector {selector!r} ({SUPPORTED_HINT})")
        tag, id_, cls = m.group(1), m.group(2), [c for c in (m.group(3) or "").split(".") if c]
        return [e for e in self.elements
                if (not tag or e.tag == tag.lower()) and (not id_ or e.id == id_)
                and all(c in e.classes for c in cls)]


# ── JS expression evaluation (no real JS) ────────────────────────────────

_STR = r"""(?:'([^'\\]*)'|"([^"\\]*)"|`([^`\\$]*)`)"""


def _split_top(s: str, sep: str = ",") -> list[str]:
    out, depth, buf, quote = [], 0, [], None
    for ch in s:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"`":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if "".join(buf).strip():
        out.append("".join(buf))
    return out


def _top_index(s: str, token: str) -> int:
    """Index of the first `token` at bracket depth 0 outside string literals, or -1.
    A lone '?' never matches '?.' or '??'."""
    depth, quote, i = 0, None, 0
    while i < len(s):
        ch = s[i]
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and s.startswith(token, i):
            if token == "?" and (s[i + 1:i + 2] in (".", "?") or s[i - 1:i] == "?"):
                i += 1
                continue
            return i
        i += 1
    return -1


def _balanced_outer(s: str, open_: str, close: str) -> bool:
    if not (s.startswith(open_) and s.endswith(close)):
        return False
    depth = 0
    for i, ch in enumerate(s):
        if ch == open_:
            depth += 1
        elif ch == close:
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return False
    return depth == 0


def evaluate_js(code: str, page: Page, navigate=None):
    """Evaluate a tiny, read-only subset of JS against `page`. Raises
    UnsupportedJS for anything else. `navigate(url)` handles location.href = x."""
    c = (code or "").strip()
    c = re.sub(r"^\s*return\s+", "", c)
    c = c.rstrip().rstrip(";").strip()
    # IIFEs: (() => X)() / (() => { return X; })() / (function(){ return X; })()
    m = re.fullmatch(r"\(\s*(?:\(\s*\)\s*=>|function\s*\(\s*\))\s*(.*)\)\s*\(\s*\)", c, re.DOTALL)
    if m:
        inner = m.group(1).strip()
        if inner.startswith("{") and inner.endswith("}"):
            inner = inner[1:-1].strip()
            if not re.match(r"^return\b", inner) or ";" in inner.rstrip(";"):
                raise UnsupportedJS(f"multi-statement function bodies are not supported ({SUPPORTED_HINT})")
        return evaluate_js(inner, page, navigate)
    while _balanced_outer(c, "(", ")"):
        c = c[1:-1].strip()
    if not c:
        raise UnsupportedJS("empty expression")
    # a ? b : c  /  a || b  /  a ?? b  /  a && b  (lowest precedence first)
    q = _top_index(c, "?")
    if q > 0:
        rest = c[q + 1:]
        colon = _top_index(rest, ":")
        if colon < 0:
            raise UnsupportedJS(f"malformed conditional ({SUPPORTED_HINT})")
        cond = evaluate_js(c[:q], page, navigate)
        return evaluate_js(rest[:colon] if cond else rest[colon + 1:], page, navigate)
    for op in ("||", "??", "&&"):
        i = _top_index(c, op)
        if i > 0:
            left = evaluate_js(c[:i], page, navigate)
            if op == "||":
                return left if left else evaluate_js(c[i + 2:], page, navigate)
            if op == "??":
                return left if left is not None else evaluate_js(c[i + 2:], page, navigate)
            return evaluate_js(c[i + 2:], page, navigate) if left else left
    for op in ("===", "!==", "==", "!="):
        i = _top_index(c, op)
        if i > 0:
            a = evaluate_js(c[:i], page, navigate)
            b = evaluate_js(c[i + len(op):], page, navigate)
            return (a == b) if op in ("===", "==") else (a != b)
    if c in ("null", "undefined"):
        return None
    if c in ("true", "false"):
        return c == "true"
    m = re.fullmatch(r"JSON\.stringify\((.*?)(?:,\s*null\s*,\s*\d+)?\)", c, re.DOTALL)
    if m and _balanced_outer("(" + m.group(1) + ")", "(", ")"):
        return json.dumps(evaluate_js(m.group(1), page, navigate), ensure_ascii=False)
    m = re.fullmatch(r"(?:window\.|document\.)?location(?:\.href)?\s*=\s*" + _STR, c)
    if m:
        url = next(g for g in m.groups() if g is not None)
        if navigate:
            navigate(url)
        return url
    m = re.fullmatch(_STR, c)
    if m:
        return next(g for g in m.groups() if g is not None)
    if re.fullmatch(r"-?\d+(\.\d+)?", c):
        return float(c) if "." in c else int(c)
    if _balanced_outer(c, "{", "}"):
        out = {}
        for part in _split_top(c[1:-1]):
            if not part.strip():
                continue
            kv = _split_top(part, ":")
            if len(kv) == 1:  # shorthand {title} is unsupported (no variables)
                raise UnsupportedJS(f"unsupported object entry {part.strip()!r} ({SUPPORTED_HINT})")
            key = kv[0].strip().strip("'\"")
            out[key] = evaluate_js(":".join(kv[1:]), page, navigate)
        return out
    if _balanced_outer(c, "[", "]"):
        return [evaluate_js(p, page, navigate) for p in _split_top(c[1:-1]) if p.strip()]
    # suffixes: .trim(), .slice(a, b) / .substring(a, b) / .substr(a, n)
    m = re.fullmatch(r"(.*)\.trim\(\)", c, re.DOTALL)
    if m:
        v = evaluate_js(m.group(1), page, navigate)
        return v.strip() if isinstance(v, str) else v
    m = re.fullmatch(r"(.*)\.(slice|substring|substr)\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)", c, re.DOTALL)
    if m:
        v = evaluate_js(m.group(1), page, navigate)
        if not isinstance(v, str):
            raise UnsupportedJS(f"{m.group(2)} on a non-string ({SUPPORTED_HINT})")
        a = int(m.group(3))
        b = m.group(4)
        if b is None:
            return v[a:]
        b = int(b)
        return v[a:a + b] if m.group(2) == "substr" else v[a:b]
    m = re.fullmatch(r"(.*)\.length", c, re.DOTALL)
    if m:
        inner = m.group(1).strip()
        q = re.fullmatch(r"document\.querySelectorAll\(\s*" + _STR + r"\s*\)", inner)
        if q:
            return len(page.select(next(g for g in q.groups() if g is not None)))
        v = evaluate_js(inner, page, navigate)
        if isinstance(v, (str, list)):
            return len(v)
        raise UnsupportedJS(f".length of a non-string ({SUPPORTED_HINT})")

    e = re.sub(r"\s+", "", c)
    e = re.sub(r"^window\.", "", e)
    simple = {
        "document.title": lambda: page.title,
        "document.body.innerText": lambda: page.text,
        "document.body.textContent": lambda: page.text,
        "document.documentElement.innerText": lambda: page.text,
        "document.documentElement.textContent": lambda: page.text,
        "document.body.innerHTML": lambda: page.body_html,
        "document.body.outerHTML": lambda: f"<body>{page.body_html}</body>",
        "document.documentElement.outerHTML": lambda: page.html,
        "document.documentElement.innerHTML": lambda: page.html,
        "location.href": lambda: page.url,
        "document.location.href": lambda: page.url,
        "location.toString()": lambda: page.url,
        "document.URL": lambda: page.url,
        "document.documentURI": lambda: page.url,
        "location.hostname": lambda: re.sub(r"^[a-z]+://([^/:]*).*$", r"\1", page.url),
        "document.readyState": lambda: "complete",
        # truthy stand-ins (as JSON-serialised elements would print) for `document.body ? ... : ...`
        "document.body": lambda: "[object HTMLBodyElement]",
        "document.documentElement": lambda: "[object HTMLHtmlElement]",
    }
    if e in simple:
        return simple[e]()
    m = re.fullmatch(r"document\.(querySelector|getElementById)\(\s*" + _STR + r"\s*\)\s*\??\s*\.\s*(innerText|textContent)",
                     c, re.DOTALL)
    if m:
        how, arg = m.group(1), next(g for g in m.groups()[1:4] if g is not None)
        els = page.select(("#" + arg) if how == "getElementById" else arg)
        if not els:
            raise UnsupportedJS(f"TypeError: Cannot read properties of null (reading '{m.group(5)}')")
        return els[0].text
    m = re.fullmatch(r"document\.(querySelector|getElementById)\(\s*" + _STR + r"\s*\)", c, re.DOTALL)
    if m:  # bare element: truthy marker or null, for `document.querySelector('h1') ? ... : null`
        how, arg = m.group(1), next(g for g in m.groups()[1:4] if g is not None)
        els = page.select(("#" + arg) if how == "getElementById" else arg)
        return f"[object HTML{els[0].tag.upper()}Element]" if els else None
    raise UnsupportedJS(f"unsupported expression {c[:120]!r}: {SUPPORTED_HINT}")


# ── server ────────────────────────────────────────────────────────────────

class FakeBrowser:
    """Token-checked fake Browser API. Use as a context manager or start()/stop()."""

    def __init__(self, pages: dict | None = None, home: str = "about:blank",
                 token: str | None = None):
        self.pages = {normalize_url(u): (p or {}) for u, p in (pages or {}).items()}
        self.home = home or "about:blank"
        self.token = token or secrets.token_urlsafe(24)
        self.current = Page("about:blank", None)
        self.logs: list = []
        self.calls: list[dict] = []
        self.opened = False
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int | None:
        return self._server.server_address[1] if self._server else None

    def navigate(self, url: str) -> None:
        url = normalize_url(url)
        self.current = Page(url, self.pages.get(url))
        self.logs.extend(self.current.logs)

    def calls_since(self, index: int) -> list[dict]:
        with self._lock:
            return [dict(c) for c in self.calls[index:]]

    # request handling (pure; the HTTP handler is a thin shell around it)
    def handle(self, method: str, path: str, headers: dict, body: bytes) -> tuple[int, dict]:
        h = {k.lower(): v for k, v in headers.items()}
        rec = {"t": round(time.monotonic() - self._t0, 3), "method": method, "path": path.split("?")[0],
               "body": None, "authorized": False}
        try:
            rec["body"] = json.loads(body.decode("utf-8")) if body else {}
        except (ValueError, UnicodeDecodeError):
            rec["body"] = {"_raw": body[:500].decode("utf-8", "replace")}
        status, resp = self._dispatch(method, rec["path"], h, rec)
        rec["status"] = status
        rec["response"] = resp
        rec["url_after"] = self.current.url
        with self._lock:
            self.calls.append(rec)
        return status, resp

    def _dispatch(self, method, path, h, rec):
        if "origin" in h:
            return 403, {"error": "cross-origin requests are not allowed"}
        m = re.fullmatch(r"Bearer\s+(\S+)", h.get("authorization", ""), re.IGNORECASE)
        if not m or not secrets.compare_digest(m.group(1), self.token):
            return 401, {"error": "unauthorized"}
        rec["authorized"] = True
        if method == "POST" and not re.match(r"application/json\b", h.get("content-type", ""), re.IGNORECASE):
            return 415, {"error": "Content-Type must be application/json"}
        data = rec["body"] if isinstance(rec["body"], dict) else {}
        if method == "POST" and path == "/browser/open":
            self.opened = True
            self.navigate(data.get("url") or self.home)
            return 200, {"ok": True}
        if method == "POST" and path == "/browser/navigate":
            if not data.get("url"):
                return 200, {"error": "url is required"}
            self.opened = True
            self.navigate(str(data["url"]))
            return 200, {"ok": True}
        if method == "POST" and path == "/browser/execute":
            try:
                result = evaluate_js(str(data.get("code", "")), self.current, self.navigate)
            except UnsupportedJS as e:
                return 200, {"ok": False, "error": str(e)}
            return 200, {"ok": True, "result": result}
        if method == "GET" and path == "/browser/url":
            return 200, {"url": self.current.url}
        if method == "GET" and path == "/browser/logs":
            return 200, {"logs": self.logs[-100:]}
        if method == "POST" and path == "/browser/logs/clear":
            self.logs.clear()
            return 200, {"ok": True}
        if method == "POST" and path == "/browser/screenshot":
            # Nothing is written anywhere: a fake path inside a virtual folder.
            base = re.split(r"[\\/]", str(data.get("path") or ""))[-1]  # like main.js: a file name only
            name = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".") or "shot.png"
            if not name.lower().endswith(".png"):
                name += ".png"
            return 200, {"ok": True, "path": f"<fake-browser>/screenshots/{name}"}
        return 404, {"error": "Not found"}

    # lifecycle
    def start(self) -> "FakeBrowser":
        fb = self

        class Handler(BaseHTTPRequestHandler):
            def _go(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                status, resp = fb.handle(self.command, self.path, dict(self.headers.items()), body)
                out = json.dumps(resp).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                if status == 401:
                    self.send_header("WWW-Authenticate", "Bearer")
                self.end_headers()
                self.wfile.write(out)

            do_GET = do_POST = do_PUT = do_DELETE = _go

            def log_message(self, *a):  # keep stdout clean
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
