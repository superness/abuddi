from session_title import (
    clean_title, heuristic_summary, first_user_text,
    first_assistant_text, _needs_title,
)


def test_clean_title_strips_quotes_and_caps_words():
    assert clean_title('"Hello there world"') == "Hello there world"
    long = "one two three four five six seven eight nine ten"
    assert clean_title(long) == "one two three four five six seven eight"


def test_clean_title_collapses_whitespace_and_trailing_punct():
    assert clean_title("  Foo   bar.  ") == "Foo bar"


def test_clean_title_empty():
    assert clean_title("") == ""


def test_heuristic_summary_first_user_message():
    h = [{"role": "system", "content": "sys"},
         {"role": "user", "content": "Open the browser and list APIs"},
         {"role": "assistant", "content": "ok"}]
    assert heuristic_summary(h) == "Open the browser and list APIs"


def test_heuristic_summary_truncates():
    h = [{"role": "user", "content": "x" * 200}]
    out = heuristic_summary(h)
    assert out.endswith("…") and len(out) <= 71


def test_heuristic_summary_none_when_no_user():
    assert heuristic_summary([{"role": "assistant", "content": "hi"}]) is None


def test_first_user_and_assistant_text():
    h = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert first_user_text(h) == "q"
    assert first_assistant_text(h) == "a"


def test_needs_title_true_for_fresh_exchange():
    assert _needs_title({"history": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) is True


def test_needs_title_false_when_summary_set():
    assert _needs_title({"summary": "Has one", "history": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) is False


def test_needs_title_false_without_assistant():
    assert _needs_title({"history": [{"role": "user", "content": "q"}]}) is False


import asyncio
import session_title as st


class _FakeMessage:
    def __init__(self, content): self.message = type("M", (), {"content": content})


class _FakeResp:
    def __init__(self, content): self.choices = [_FakeMessage(content)]


class _FakeClient:
    def __init__(self, content=None, raise_exc=None):
        self._content = content
        self._raise = raise_exc
        async def _create(**kwargs):
            if self._raise:
                raise self._raise
            return _FakeResp(self._content)
        self.chat = type("C", (), {"completions": type("X", (), {"create": staticmethod(_create)})})


def test_generate_title_success(monkeypatch):
    monkeypatch.setattr(st, "_make_client", lambda: _FakeClient(content='"My Nice Title"'))
    out = asyncio.run(st.generate_title("first user msg", "assistant reply"))
    assert out == "My Nice Title"


def test_generate_title_none_on_error(monkeypatch):
    monkeypatch.setattr(st, "_make_client", lambda: _FakeClient(raise_exc=RuntimeError("boom")))
    assert asyncio.run(st.generate_title("u", "a")) is None


def test_generate_title_none_without_client(monkeypatch):
    monkeypatch.setattr(st, "_make_client", lambda: None)
    assert asyncio.run(st.generate_title("u", "a")) is None


def test_generate_title_none_on_blank(monkeypatch):
    monkeypatch.setattr(st, "_make_client", lambda: _FakeClient(content="   "))
    assert asyncio.run(st.generate_title("u", "a")) is None
