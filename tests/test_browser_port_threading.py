import asyncio
import pytest
import engine
import agent_orchestrator as ao


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.SESSIONS_DIR", str(tmp_path))
    return tmp_path


def test_create_session_stores_browser_port(sessions_dir):
    s = engine.create_session(browser_port=51234)
    assert s["browser_port"] == 51234


def test_create_session_defaults_browser_port_none(sessions_dir):
    s = engine.create_session()
    assert s["browser_port"] is None


def test_create_sub_agent_session_passes_browser_port():
    # Fake engine records the create_session kwargs and stubs chat_session.
    class FakeEngine:
        def __init__(self):
            self.kwargs = None
        def create_session(self, **kw):
            self.kwargs = kw
            return {"id": "child123"}
        async def chat_session(self, *a, **k):
            if False:
                yield {}
            return
    fake = FakeEngine()
    disp = ao.SubAgentDispatch(fake)
    ao.reload_agents()
    subtask = {"name": "t", "hat": "sub-ic", "context": "do it",
               "workingDirectory": "C:/github/deepconsole"}

    async def go():
        info = await disp._create_sub_agent_session(
            parent_session_id="parent", subtask=subtask, owner="local",
            dispatch_id="d1", progress_queue=None, depth=0, browser_port=51234)
        info["future"].cancel()  # stop the _run_child task
        try:
            await info["future"]
        except asyncio.CancelledError:
            pass
    asyncio.run(go())
    assert fake.kwargs is not None
    assert fake.kwargs.get("browser_port") == 51234
