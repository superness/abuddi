"""
Browser Automation API Server
==============================
A standalone FastAPI server that controls an embedded Chromium (webview) window.
Runs on port 9100 by default.

Endpoints (all /browser/*):
  POST /browser/open       — Launch/open the browser window
  POST /browser/navigate   — Navigate to a URL
  POST /browser/execute    — Run JS in the page
  GET  /browser/url        — Get current URL
  GET  /browser/logs       — Get recent console logs
  POST /browser/logs/clear — Clear console log buffer

This is the backend that the LLM browser_* tools (in tools.py) call into.
Uses Playwright (Chromium) as the headless/bypass browser engine.
"""

import asyncio
import json
import logging
import os
import sys
import traceback
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import obslog

# ── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [browser_api] %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)
log = logging.getLogger("browser_api")

# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(title="Browser Automation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _browser_access_log(request, call_next):
    """Log every browser command + which client issued it (the executor side of automation)."""
    client = f"{request.client.host}:{request.client.port}" if request.client else None
    obslog.event("browser", "request", method=request.method, path=request.url.path, client=client)
    return await call_next(request)


# ── Pydantic models ──────────────────────────────────────────────────────────


class NavigateRequest(BaseModel):
    url: str = Field(..., description="URL to navigate to")


class ExecuteRequest(BaseModel):
    code: str = Field(..., description="JavaScript code to execute in the page")


# ── Global browser state ──────────────────────────────────────────────────────
# A single browser instance is shared across requests. Lazy-launched on first
# /browser/open call or on first tool use that needs it.

_browser = None      # playwright async browser
_context = None      # browser context
_page = None         # active page
_console_logs = []   # circular buffer of console messages
_logs_lock = asyncio.Lock()
MAX_CONSOLE_LOGS = 500


def _log(msg: str, *args) -> None:
    log.info(msg, *args)


# ── Playwright lifecycle ─────────────────────────────────────────────────────


async def _get_page():
    """Return the active page, launching the browser if needed."""
    global _browser, _context, _page
    if _page is not None:
        return _page
    # Auto-launch if a tool call comes in without explicit /browser/open
    await _launch_browser()
    return _page


async def _launch_browser():
    """Launch a Chromium browser via Playwright and open a blank page."""
    global _browser, _context, _page, _console_logs

    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError(
            "playwright is not installed. Run: pip install playwright && playwright install chromium"
        )

    _log("Launching Chromium via Playwright...")
    p = await async_playwright().start()
    _browser = await p.chromium.launch(
        headless=False,  # Set to True if you want no visible window
        args=[
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-setuid-sandbox",
        ],
    )
    _context = await _browser.new_context(
        viewport={"width": 1280, "height": 720},
        user_agent=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
    )
    _page = await _context.new_page()

    # Capture console messages
    _page.on("console", _on_console_message)
    _page.on("pageerror", _on_page_error)

    await _page.goto("about:blank")
    _log("Browser launched successfully.")


async def _on_console_message(msg):
    """Capture browser console messages into a circular buffer."""
    async with _logs_lock:
        _console_logs.append({
            "type": msg.type,
            "text": msg.text,
            "location": str(msg.location) if msg.location else "",
        })
        if len(_console_logs) > MAX_CONSOLE_LOGS:
            _console_logs.pop(0)


async def _on_page_error(error):
    """Capture page-level JS errors."""
    async with _logs_lock:
        _console_logs.append({
            "type": "error",
            "text": str(error),
            "location": "",
        })
        if len(_console_logs) > MAX_CONSOLE_LOGS:
            _console_logs.pop(0)


async def _close_browser():
    """Close the browser and clean up resources."""
    global _browser, _context, _page
    try:
        if _page is not None:
            await _page.close()
    except Exception:
        pass
    try:
        if _context is not None:
            await _context.close()
    except Exception:
        pass
    try:
        if _browser is not None:
            await _browser.close()
    except Exception:
        pass
    _page = None
    _context = None
    _browser = None
    _log("Browser closed.")


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.post("/browser/open")
async def browser_open():
    """Open/launch the browser window. Idempotent — safe to call repeatedly."""
    global _page
    try:
        if _page is not None:
            return {"status": "ok", "message": "Browser already open"}
        await _launch_browser()
        return {"status": "ok", "message": "Browser opened"}
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        log.error("browser/open error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to open browser: {e}")


@app.post("/browser/navigate")
async def browser_navigate(body: NavigateRequest):
    """Navigate to a URL. Returns the final URL after any redirects."""
    try:
        page = await _get_page()
        response = await page.goto(body.url, wait_until="domcontentloaded", timeout=30000)
        final_url = page.url
        status_code = response.status if response else 0
        _log("Navigated to %s → %s (HTTP %d)", body.url, final_url, status_code)
        return {
            "status": "ok",
            "url": final_url,
            "status_code": status_code,
        }
    except Exception as e:
        log.error("browser/navigate error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Navigation failed: {e}")


@app.post("/browser/execute")
async def browser_execute(body: ExecuteRequest):
    """Execute JavaScript in the page and return the result."""
    try:
        page = await _get_page()
        result = await page.evaluate(body.code)
        _log("Executed JS (%d chars)", len(body.code))
        return {"status": "ok", "result": result}
    except Exception as e:
        log.error("browser/execute error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"JS execution failed: {e}")


@app.get("/browser/url")
async def browser_get_url():
    """Return the browser's current URL."""
    try:
        page = await _get_page()
        url = page.url
        return {"status": "ok", "url": url}
    except Exception as e:
        log.error("browser/url error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get URL: {e}")


@app.get("/browser/logs")
async def browser_get_logs():
    """Return recent console log entries from the browser."""
    async with _logs_lock:
        logs_copy = list(_console_logs)
    return {"status": "ok", "logs": logs_copy}


@app.post("/browser/logs/clear")
async def browser_logs_clear():
    """Clear the console log buffer."""
    global _console_logs
    async with _logs_lock:
        _console_logs = []
    return {"status": "ok", "message": "Logs cleared"}


@app.post("/browser/close")
async def browser_close():
    """Close the browser and free resources."""
    await _close_browser()
    return {"status": "ok", "message": "Browser closed"}


@app.get("/health")
async def health():
    """Health check — reports whether the browser is currently open."""
    return {
        "status": "ok",
        "service": "browser-api",
        "browser_open": _page is not None,
        "console_logs_count": len(_console_logs),
    }


# ── Shutdown hook ────────────────────────────────────────────────────────────


@app.on_event("shutdown")
async def shutdown():
    _log("Shutting down — closing browser...")
    await _close_browser()


# ── Main entrypoint ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.getenv("BROWSER_API_PORT", "9100"))
    _log("Starting Browser Automation API on port %d", port)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="info",
    )
