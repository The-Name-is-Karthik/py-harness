"""`web_fetch` tool: read a public web page (docs, READMEs) as plain text."""

from __future__ import annotations

import ipaddress
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from harness.registry import ToolRegistry, _truncate

MAX_BYTES = 2_000_000
_SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}
_BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "section"}


class WebFetchArgs(BaseModel):
    url: str = Field(description="Public http(s) URL to read.")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


def check_public_url(url: str) -> None:
    """Reject non-http(s) URLs and hosts that resolve to private/loopback/link-local addresses."""
    parsed = urlparse(url)
    host = parsed.hostname
    if parsed.scheme not in {"http", "https"} or not host:
        raise ValueError(f"web_fetch only supports http(s) URLs, got '{url}'.")
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve host '{host}'.") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise ValueError(
                f"Refusing to fetch '{host}': it resolves to a non-public address ({ip}). "
                "Use browser_check for local pages."
            )


def make_web_fetch(transport: httpx.AsyncBaseTransport | None = None, *, check_dns: bool = True):
    async def web_fetch(url: str) -> str:
        if check_dns:
            check_public_url(url)
        async with httpx.AsyncClient(
            transport=transport, follow_redirects=False, timeout=15, headers={"User-Agent": "py-harness"}
        ) as client:
            for _ in range(5):  # follow redirects manually so each hop is re-validated
                async with client.stream("GET", url) as resp:
                    if resp.is_redirect and resp.headers.get("location"):
                        url = str(resp.url.join(resp.headers["location"]))
                        if check_dns:
                            check_public_url(url)
                        continue
                    if resp.status_code >= 400:
                        raise RuntimeError(f"HTTP {resp.status_code} for {url}")
                    body = b""
                    async for chunk in resp.aiter_bytes():
                        body += chunk
                        if len(body) > MAX_BYTES:
                            break
                    ctype = resp.headers.get("content-type", "")
                    text = body[:MAX_BYTES].decode(resp.encoding or "utf-8", errors="replace")
                    if "html" in ctype or text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
                        text = html_to_text(text)
                    return _truncate(f"URL: {url}\n\n{text}")
        raise RuntimeError("Too many redirects.")

    return web_fetch


def register_web_fetch_tool(registry: ToolRegistry) -> None:
    registry.register(
        "web_fetch",
        "Fetch a public web page (library docs, READMEs, API references) and return it as plain "
        "text. Public internet only; use browser_check for local pages.",
        WebFetchArgs,
        make_web_fetch(),
        is_read_only=False,  # network egress: needs approval in default mode, denied in plan mode
    )
