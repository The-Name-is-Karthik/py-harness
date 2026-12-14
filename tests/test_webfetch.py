"""web_fetch with a mock transport (no real network)."""

from __future__ import annotations

import httpx
import pytest

from harness.webfetch import check_public_url, html_to_text, make_web_fetch


def test_html_to_text_drops_scripts_and_keeps_structure() -> None:
    html = "<html><head><title>x</title><style>a{}</style></head><body><h1>Docs</h1><script>evil()</script><p>Use <b>foo()</b> now.</p><li>one</li></body></html>"
    assert html_to_text(html) == "Docs\nUse foo() now.\none"


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1/", "http://localhost:8000/", "http://169.254.169.254/latest/meta-data", "http://10.0.0.5/", "file:///etc/passwd", "ftp://x.com/a"]
)
def test_blocks_private_and_non_http_targets(url: str) -> None:
    with pytest.raises(ValueError):
        check_public_url(url)


async def test_fetch_converts_html_and_follows_redirects() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(302, headers={"location": "/new"})
        return httpx.Response(200, headers={"content-type": "text/html"}, text="<h1>API</h1><p>call it</p>")

    fetch = make_web_fetch(httpx.MockTransport(handler), check_dns=False)
    out = await fetch("https://docs.example.com/old")
    assert "URL: https://docs.example.com/new" in out and "API\ncall it" in out


async def test_fetch_plain_text_http_error_and_redirect_loop() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/txt":
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="raw <b>text</b>")
        if request.url.path == "/loop":
            return httpx.Response(302, headers={"location": "/loop"})
        return httpx.Response(404)

    fetch = make_web_fetch(httpx.MockTransport(handler), check_dns=False)
    assert "raw <b>text</b>" in await fetch("https://x.example.com/txt")
    with pytest.raises(RuntimeError, match="HTTP 404"):
        await fetch("https://x.example.com/missing")
    with pytest.raises(RuntimeError, match="Too many redirects"):
        await fetch("https://x.example.com/loop")
