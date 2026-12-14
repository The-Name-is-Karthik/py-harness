"""browser_check with a fake Playwright (no browser, no network)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from harness.browser import INSTALL_HINT, make_browser_check, validate_local_url


class FakePage:
    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}
        self.actions: list[str] = []

    def on(self, event: str, fn: Any) -> None:
        self.handlers[event] = fn

    async def goto(self, url: str, **kw: Any) -> None:
        self.actions.append(f"goto {url}")
        self.handlers["console"](types.SimpleNamespace(type="error", text="TypeError: x is undefined"))
        self.handlers["response"](types.SimpleNamespace(status=404, url="http://localhost/missing.js"))

    async def click(self, sel: str, **kw: Any) -> None:
        self.actions.append(f"click {sel}")

    async def fill(self, sel: str, value: str, **kw: Any) -> None:
        self.actions.append(f"fill {sel}={value}")

    async def title(self) -> str:
        return "Todo App"

    async def inner_text(self, sel: str) -> str:
        return "My todos\nbuy milk"

    async def screenshot(self, path: str, **kw: Any) -> None:
        Path(path).write_bytes(b"png")

    async def wait_for_timeout(self, ms: int) -> None:
        self.actions.append(f"wait {ms}")


def _install_fake_playwright(monkeypatch: pytest.MonkeyPatch, page: FakePage) -> None:
    class Browser:
        async def new_page(self) -> FakePage:
            return page

        async def close(self) -> None:
            pass

    class Chromium:
        async def launch(self) -> Browser:
            return Browser()

    class Ctx:
        async def __aenter__(self) -> Any:
            return types.SimpleNamespace(chromium=Chromium())

        async def __aexit__(self, *a: object) -> None:
            pass

    api = types.ModuleType("playwright.async_api")
    api.async_playwright = lambda: Ctx()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.async_api", api)


async def test_browser_check_reports_text_errors_steps_and_screenshot(tmp_path: Path, monkeypatch) -> None:
    page = FakePage()
    _install_fake_playwright(monkeypatch, page)
    out = await make_browser_check(tmp_path)(
        "http://localhost:3000/",
        steps=[{"action": "fill", "selector": "#new", "value": "buy milk"}, {"action": "click", "selector": "text=Add"}],
        screenshot="shots/home.png",
    )
    assert "Title: Todo App" in out and "buy milk" in out
    assert "TypeError: x is undefined" in out and "404 http://localhost/missing.js" in out
    assert "Steps: fill #new; click text=Add" in out
    assert page.actions[:3] == ["goto http://localhost:3000/", "fill #new=buy milk", "click text=Add"]
    assert (tmp_path / "shots" / "home.png").read_bytes() == b"png"


async def test_screenshot_must_stay_in_workspace(tmp_path: Path, monkeypatch) -> None:
    _install_fake_playwright(monkeypatch, FakePage())
    with pytest.raises(ValueError):
        await make_browser_check(tmp_path)("http://localhost:1/", screenshot="../escape.png")


def test_only_local_urls_allowed() -> None:
    assert validate_local_url("http://127.0.0.1:8000/x")
    for bad in ("https://example.com", "file:///etc/passwd", "http://evil.com:80@localhost.evil.com/"):
        with pytest.raises(ValueError, match="only opens local pages"):
            validate_local_url(bad)


async def test_missing_playwright_gives_install_hint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.async_api", None)
    with pytest.raises(RuntimeError, match="playwright install chromium"):
        await make_browser_check(tmp_path)("http://localhost:1/")
    assert "pip install playwright" in INSTALL_HINT


async def test_failed_step_is_reported_not_raised(tmp_path: Path, monkeypatch) -> None:
    class BrokenPage(FakePage):
        async def click(self, sel: str, **kw: Any) -> None:
            raise TimeoutError("Page.click: Timeout 5000ms exceeded.\nCall log: waiting for locator")

    _install_fake_playwright(monkeypatch, BrokenPage())
    out = await make_browser_check(tmp_path)(
        "http://localhost:1/", steps=[{"action": "click", "selector": "#missing"}]
    )
    assert "FAILED click #missing: Page.click: Timeout" in out and "Title: Todo App" in out


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            return Path(pw.chromium.executable_path).exists()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _chromium_available(), reason="Playwright Chromium not installed")
async def test_real_chromium_against_local_server(tmp_path: Path) -> None:
    import functools
    import http.server
    import threading

    (tmp_path / "index.html").write_text(
        "<title>T</title><input id=i><button id=b onclick=\"document.getElementById('o').textContent="
        "document.getElementById('i').value\">go</button><p id=o></p><script>console.error('boom')</script>"
    )
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        out = await make_browser_check(tmp_path)(
            f"http://127.0.0.1:{server.server_port}/index.html",
            steps=[{"action": "fill", "selector": "#i", "value": "hello"}, {"action": "click", "selector": "#b"}],
            screenshot="s.png",
        )
    finally:
        server.shutdown()
    assert "Title: T" in out and "Steps: fill #i; click #b" in out
    assert "boom" in out and "hello" in out
    assert (tmp_path / "s.png").stat().st_size > 0
