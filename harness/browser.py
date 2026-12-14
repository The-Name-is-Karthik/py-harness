"""`browser_check` tool: load a local page in headless Chromium and report what a user would see.

Text-only by design (the message format carries no images): it returns the page title, visible
text, console errors and failed requests, after optional click/fill steps, and can save a
screenshot to a file. Playwright is optional and imported lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from harness.registry import ToolRegistry, _truncate

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}
INSTALL_HINT = (
    "Playwright is not installed. Install it with `pip install playwright` and "
    "`playwright install chromium`, then retry."
)


class BrowserStep(BaseModel):
    action: Literal["click", "fill", "press", "wait"] = Field(description="What to do.")
    selector: str | None = Field(default=None, description="CSS or text selector (click/fill/press).")
    value: str | None = Field(default=None, description="Text for fill, key for press, ms for wait.")


class BrowserCheckArgs(BaseModel):
    url: str = Field(description="http://localhost:PORT/... page to open (local pages only).")
    steps: list[BrowserStep] = Field(default_factory=list, description="Optional interactions, in order.")
    screenshot: str | None = Field(default=None, description="Workspace-relative PNG path to save.")


def validate_local_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or (parsed.hostname or "") not in LOCAL_HOSTS:
        raise ValueError(
            f"browser_check only opens local pages (localhost / 127.0.0.1), got '{url}'. "
            "Use web_fetch for external pages."
        )
    return url


async def _apply_step(page: Any, step: BrowserStep) -> str:
    sel, val = step.selector, step.value
    if step.action == "wait":
        await page.wait_for_timeout(int(val or 500))
        return f"waited {val or 500}ms"
    if not sel:
        raise ValueError(f"step '{step.action}' needs a selector")
    if step.action == "click":
        await page.click(sel, timeout=5000)
    elif step.action == "fill":
        await page.fill(sel, val or "", timeout=5000)
    else:
        await page.press(sel, val or "Enter", timeout=5000)
    return f"{step.action} {sel}"


def make_browser_check(cwd: Path):
    async def browser_check(
        url: str, steps: list[BrowserStep | dict[str, Any]] | None = None, screenshot: str | None = None
    ) -> str:
        validate_local_url(url)
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(INSTALL_HINT) from exc
        parsed = [s if isinstance(s, BrowserStep) else BrowserStep.model_validate(s) for s in steps or []]
        console_errors: list[str] = []
        failed: list[str] = []
        log: list[str] = []
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                page = await browser.new_page()
                page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                page.on("pageerror", lambda e: console_errors.append(f"uncaught: {e}"))
                page.on("requestfailed", lambda r: failed.append(r.url))
                page.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 else None)
                await page.goto(url, wait_until="load", timeout=15000)
                for step in parsed:
                    try:
                        log.append(await _apply_step(page, step))
                    except Exception as exc:  # noqa: BLE001 - report, don't crash: page state is evidence
                        first = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
                        log.append(f"FAILED {step.action} {step.selector or ''}: {first}")
                        break
                title = await page.title()
                text = await page.inner_text("body")
                if screenshot:
                    target = (cwd / screenshot).resolve()
                    target.relative_to(cwd.resolve())  # must stay inside the workspace
                    target.parent.mkdir(parents=True, exist_ok=True)
                    await page.screenshot(path=str(target), full_page=True)
            finally:
                await browser.close()
        parts = [f"URL: {url}", f"Title: {title}"]
        if log:
            parts.append("Steps: " + "; ".join(log))
        parts.append("Console errors: " + ("; ".join(console_errors[:10]) or "none"))
        parts.append("Failed requests: " + ("; ".join(failed[:10]) or "none"))
        if screenshot:
            parts.append(f"Screenshot saved to {screenshot}")
        parts.append("--- visible text ---\n" + (text.strip() or "(page body is empty)"))
        return _truncate("\n".join(parts))

    return browser_check


def register_browser_tool(registry: ToolRegistry, cwd: Path) -> None:
    registry.register(
        "browser_check",
        "Open a LOCAL page (e.g. the dev server you started with bg_start) in headless Chromium "
        "and return its title, visible text, console errors and failed requests, optionally "
        "after click/fill steps. Use it to verify web UIs actually render and work.",
        BrowserCheckArgs,
        make_browser_check(cwd),
        is_read_only=False,
    )
