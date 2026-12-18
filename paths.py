"""Single source of truth for where abuddi reads bundled files and writes state.

RESOURCE_DIR  read-only files shipped with the app (agents/*.json, index.html,
              monitor.html). sys._MEIPASS when frozen by PyInstaller, else the
              abuddi source folder.
DATA_DIR      all writable state (sessions, memory_store, knowledge.json,
              grimoires, logs, user agents). $ABUDDI_DATA_DIR if set; else
              %LOCALAPPDATA%\\abuddi when frozen; else the source folder, so a
              dev checkout behaves exactly as before. Created if missing.

Nothing here depends on the current working directory. No data is migrated
automatically when DATA_DIR differs from the source folder.
"""
import os
import sys

SOURCE_DIR = os.path.dirname(os.path.abspath(__file__))
FROZEN = bool(getattr(sys, "frozen", False))


def _resource_dir() -> str:
    if FROZEN:
        return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    return SOURCE_DIR


def _data_dir() -> str:
    env = os.environ.get("ABUDDI_DATA_DIR", "").strip()
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if FROZEN:
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "abuddi")
    return SOURCE_DIR


RESOURCE_DIR = _resource_dir()
DATA_DIR = _data_dir()
os.makedirs(DATA_DIR, exist_ok=True)


def resource_path(*parts: str) -> str:
    return os.path.join(RESOURCE_DIR, *parts)


def data_path(*parts: str) -> str:
    return os.path.join(DATA_DIR, *parts)


def _read_version() -> str:
    try:
        with open(resource_path("VERSION"), encoding="utf-8") as f:
            return f.read().strip() or "0.0.0"
    except OSError:
        return "0.0.0"


VERSION = _read_version()
