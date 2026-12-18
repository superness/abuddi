"""Start and stop an isolated abuddi backend for one eval run.

Each run gets: a free port, a fresh temp ABUDDI_DATA_DIR, a random
ABUDDI_AUTH_TOKEN, a temp workspace (every session's working_dir) and a
separate "default working dir" sentinel (ABUDDI_DEFAULT_WORKING_DIR), and a
throwaway process CWD (backend_cwd). The source backend is started with
``--app-dir <repo>`` so its CWD is NOT the repo: delegated children have been
seen resolving a relative workingDirectory (".") against the process CWD.
Anything that lands in default_wd or backend_cwd was written by a session that
lost its working_dir -- which is itself a finding, and snapshots record it.

The DeepSeek key is read from the environment or the repo's .env and passed
only through the child's environment; it is never logged or written to disk.
"""
from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import httpx

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Env vars that would make the backend touch something outside the sandbox or
# enable optional integrations (the git workflow / ClaudePlus review).
_STRIP_ENV_PREFIXES = ("ABUDDI_", "DEEPSEEK_", "OBS_LOG_DIR", "LOCALLLM_")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_deepseek_key(repo_dir: str = REPO_DIR) -> str | None:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    path = os.path.join(repo_dir, ".env")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("DEEPSEEK_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    except OSError:
        pass
    return None


def scrub(text: str, secrets_: list[str | None]) -> str:
    """Replace every secret occurrence with a placeholder."""
    for s in secrets_:
        if s:
            text = text.replace(s, "<redacted>")
    return text


class BackendProcess:
    """One isolated backend. Use as a context manager."""

    def __init__(self, exe: str | None = None, python: str | None = None,
                 root: str | None = None, startup_timeout: float = 60.0,
                 extra_env: dict | None = None):
        self.exe = exe
        self.python = python or sys.executable
        self.root = root or tempfile.mkdtemp(prefix="abuddi-eval-")
        self.data_dir = os.path.join(self.root, "data")
        self.workspace = os.path.join(self.root, "workspace")
        self.default_wd = os.path.join(self.root, "default_wd")
        self.cwd_dir = os.path.join(self.root, "backend_cwd")
        for d in (self.data_dir, self.workspace, self.default_wd, self.cwd_dir):
            os.makedirs(d, exist_ok=True)
        self.token = secrets.token_urlsafe(24)
        self.port: int | None = None
        self.proc: subprocess.Popen | None = None
        self.startup_timeout = startup_timeout
        self.extra_env = extra_env or {}
        self.api_key = read_deepseek_key()
        self.stdout_path = os.path.join(self.root, "backend.out.log")
        self._out = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _env(self) -> dict:
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith(_STRIP_ENV_PREFIXES)}
        env.update({
            "ABUDDI_DATA_DIR": self.data_dir,
            "ABUDDI_AUTH_TOKEN": self.token,
            "ABUDDI_DEFAULT_WORKING_DIR": self.default_wd,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        })
        if self.api_key:
            env["DEEPSEEK_API_KEY"] = self.api_key
        env.update({k: str(v) for k, v in self.extra_env.items()})
        return env

    def start(self) -> "BackendProcess":
        self.port = free_port()
        if self.exe:
            cmd = [self.exe, "--host", "127.0.0.1", "--port", str(self.port)]
        else:
            cmd = [self.python, "-m", "uvicorn", "server:app", "--app-dir", REPO_DIR,
                   "--host", "127.0.0.1", "--port", str(self.port), "--log-level", "warning"]
        cwd = self.cwd_dir
        self._out = open(self.stdout_path, "wb")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=self._env(), stdout=self._out,
                                     stderr=subprocess.STDOUT, creationflags=flags)
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"backend exited early (code {self.proc.returncode}); "
                                   f"see {self.stdout_path}")
            try:
                r = httpx.get(self.base_url + "/health", timeout=2)
                if r.status_code == 200:
                    self.health = r.json()
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.4)
        self.stop()
        raise RuntimeError(f"backend did not become healthy in {self.startup_timeout}s")

    def stop(self) -> None:
        """Stop the backend and its whole process tree (only our own pid)."""
        if self.proc and self.proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                               capture_output=True)
            else:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._out:
            self._out.close()
            self._out = None

    def read_output(self) -> str:
        try:
            with open(self.stdout_path, encoding="utf-8", errors="replace") as f:
                return scrub(f.read(), [self.api_key, self.token])
        except OSError:
            return ""

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
