import run_backend

def test_parses_host_and_port_from_args():
    args = run_backend.parse_args(["--host", "0.0.0.0", "--port", "9001"])
    assert args.host == "0.0.0.0"
    assert args.port == 9001

def test_defaults_to_localhost_8000(monkeypatch):
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    args = run_backend.parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8000

def test_env_overrides_defaults(monkeypatch):
    monkeypatch.setenv("HOST", "127.0.0.2")
    monkeypatch.setenv("PORT", "8123")
    args = run_backend.parse_args([])
    assert args.host == "127.0.0.2"
    assert args.port == 8123
