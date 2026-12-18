# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for the frozen abuddi backend shipped inside DeepConsole.
#
#   pip install -r requirements-dev.txt
#   pyinstaller --noconfirm --clean abuddi-backend.spec
#
# ONEDIR build -> dist/abuddi-backend/abuddi-backend.exe (+ _internal/).
# Read-only resources (agents/, index.html, monitor.html, VERSION) are bundled
# and found via paths.RESOURCE_DIR (sys._MEIPASS). Writable state goes to
# paths.DATA_DIR ($ABUDDI_DATA_DIR, else %LOCALAPPDATA%\abuddi).
import glob
import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = os.path.abspath(SPECPATH)

datas = [
    (os.path.join(ROOT, "agents", "*.json"), "agents"),
    (os.path.join(ROOT, "index.html"), "."),
    (os.path.join(ROOT, "monitor.html"), "."),
    (os.path.join(ROOT, "VERSION"), "."),
]
for src, _dest in datas:
    if not glob.glob(src):
        raise SystemExit(f"abuddi-backend.spec: missing bundled resource {src}")

binaries = []
hiddenimports = []
for pkg in ("uvicorn", "fastapi", "starlette", "openai", "httpx", "httpcore",
            "pydantic", "pydantic_core", "anyio", "h11", "dotenv"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Local modules imported lazily inside functions (keep the analysis honest).
hiddenimports += [
    "server", "engine", "paths", "agent_orchestrator", "memory", "knowledge",
    "grimoire", "brain_worms", "curator", "obslog", "tools", "safety",
    "session_title", "context_manager", "browser_lease", "terminal_api",
    "git_workflow",
]
hiddenimports += collect_submodules("backends", filter=lambda name: name != "backends.ollama")

a = Analysis(
    [os.path.join(ROOT, "run_backend.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Dev/test/optional-only packages; the local mcp/ folder is a separate
    # stdio bridge, not part of the server.
    excludes=["tests", "pytest", "_pytest", "ollama", "mcp", "playwright",
              "tkinter", "matplotlib", "numpy", "IPython"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="abuddi-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # DeepConsole reads stdout/stderr; spawn with windowsHide
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="abuddi-backend",
)
