import json
import os
import subprocess
import sys

import pytest

import agent_orchestrator as ao
import paths
import server

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_dev_defaults_point_at_source_folder():
    assert paths.RESOURCE_DIR == paths.SOURCE_DIR == ROOT
    if not os.environ.get("ABUDDI_DATA_DIR"):
        assert paths.DATA_DIR == ROOT


def test_data_dir_env_override(tmp_path):
    target = tmp_path / "data"
    code = "import paths, sys; sys.stdout.write(paths.DATA_DIR)"
    env = {**os.environ, "ABUDDI_DATA_DIR": str(target)}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         capture_output=True, text=True, check=True).stdout
    assert out == str(target)
    assert target.is_dir()


def test_health_reports_version_without_paths():
    # /health is unauthenticated, so it must not leak filesystem paths.
    h = server.health()
    assert h["service"] == "localllm-abuddi"
    assert h["version"] == paths.VERSION and h["version"] != "0.0.0"
    assert "data_dir" not in h


@pytest.fixture
def split_dirs(tmp_path, monkeypatch):
    bundled, user = tmp_path / "bundled", tmp_path / "user"
    bundled.mkdir()
    user.mkdir()
    (bundled / "alpha.json").write_text(json.dumps({"id": "alpha", "name": "Bundled"}), encoding="utf-8")
    (bundled / "beta.json").write_text(json.dumps({"id": "beta", "name": "Beta"}), encoding="utf-8")
    (user / "alpha.json").write_text(json.dumps({"id": "alpha", "name": "User"}), encoding="utf-8")
    monkeypatch.setattr(ao, "BUNDLED_AGENTS_DIR", str(bundled))
    monkeypatch.setattr(ao, "AGENTS_DIR", str(user))
    yield bundled, user
    monkeypatch.undo()
    ao.reload_agents()


def test_user_agents_override_bundled(split_dirs):
    agents = ao.reload_agents()
    assert agents["alpha"]["name"] == "User"
    assert agents["beta"]["name"] == "Beta"


def test_bundled_agent_cannot_be_deleted(split_dirs):
    ao.reload_agents()
    with pytest.raises(PermissionError):
        ao.delete_agent("beta")
