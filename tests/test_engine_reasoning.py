import json
import os
import pytest
import engine


async def _drain(gen):
    return [e async for e in gen]


@pytest.fixture(autouse=True)
def _no_llm_title(monkeypatch):
    # chat_session titles the session after its first exchange; keep these
    # tests off the real DeepSeek title call (DEEPSEEK_API_KEY may be set).
    import session_title

    async def _no_title(first_user, first_assistant):
        return None
    monkeypatch.setattr(session_title, "generate_title", _no_title)


async def test_reasoning_content_persisted_on_final_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "SESSIONS_DIR", str(tmp_path))

    class FakeBackend:
        async def stream(self, messages, tools, config=None):
            yield {"type": "token", "text": "ok"}
            yield {"type": "response", "content": "ok",
                   "reasoning_content": "because reasons", "tool_calls": []}

    monkeypatch.setattr(engine, "get_backend", lambda name: FakeBackend())

    sess = engine.create_session(backend="deepseek", owner="local")
    await _drain(engine.chat_session(sess["id"], "hello", owner="local"))

    with open(os.path.join(str(tmp_path), f"local_{sess['id']}.json"), encoding="utf-8") as f:
        saved = json.load(f)
    asst = [m for m in saved["history"] if m["role"] == "assistant"][-1]
    assert asst["reasoning_content"] == "because reasons"


async def test_model_passed_to_backend_as_config(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "SESSIONS_DIR", str(tmp_path))
    seen = {}

    class FakeBackend:
        async def stream(self, messages, tools, config=None):
            seen["config"] = config
            yield {"type": "response", "content": "x",
                   "reasoning_content": None, "tool_calls": []}

    monkeypatch.setattr(engine, "get_backend", lambda name: FakeBackend())

    sess = engine.create_session(backend="deepseek", owner="local", model="deepseek-v4-pro")
    await _drain(engine.chat_session(sess["id"], "hi", owner="local"))
    assert seen["config"]["model"] == "deepseek-v4-pro"


async def test_reasoning_content_persisted_on_tool_call_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "SESSIONS_DIR", str(tmp_path))
    # Same signature as safety.safe_dispatch (engine passes the session's
    # working dir as the 4th positional arg).
    monkeypatch.setattr(engine, "safe_dispatch",
                        lambda name, args, browser_port=None, workspace=None: "tool result")

    class FakeBackend:
        def __init__(self):
            self.calls = 0

        async def stream(self, messages, tools, config=None):
            self.calls += 1
            if self.calls == 1:
                yield {"type": "response", "content": "",
                       "reasoning_content": "let me use a tool",
                       "tool_calls": [{"name": "list_directory", "args": {"path": "."}, "id": "call_1"}]}
            else:
                yield {"type": "response", "content": "final",
                       "reasoning_content": None, "tool_calls": []}

    monkeypatch.setattr(engine, "get_backend", lambda name: FakeBackend())

    sess = engine.create_session(backend="deepseek", owner="local")
    await _drain(engine.chat_session(sess["id"], "do something", owner="local"))

    with open(os.path.join(str(tmp_path), f"local_{sess['id']}.json"), encoding="utf-8") as f:
        saved = json.load(f)
    tool_asst = [m for m in saved["history"]
                 if m["role"] == "assistant" and m.get("tool_calls")][-1]
    assert tool_asst["reasoning_content"] == "let me use a tool"
