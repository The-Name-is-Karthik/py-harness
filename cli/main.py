"""Typer + Rich thin CLI client for py-harness."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel

from harness.base import BaseHarness
from harness.llm import create_model
from harness.middleware import (
    AutoCompactMiddleware,
    CostCapMiddleware,
    StuckDetectorMiddleware,
    TurnLimitMiddleware,
)
from harness.safety import ApprovalMode, SafetyPolicy

app = typer.Typer(name="py-harness", help="py-harness coding agent CLI and server.")
console = Console()


def _render_event(event_type: str, payload: dict[str, Any]) -> None:
    turn = payload.get("turn", 0)
    data = payload.get("data", {})

    if event_type == "turn_start":
        console.print(f"[dim]--- Turn {turn} ---[/dim]")
    elif event_type == "text_delta":
        text = data.get("text", "")
        if text:
            console.print(text)
    elif event_type == "tool_start":
        name = data.get("name", "tool")
        args = json.dumps(data.get("arguments", {}), indent=2)
        console.print(Panel(args, title=f"[cyan]Tool: {name}[/cyan]", border_style="cyan"))
    elif event_type == "tool_end":
        name = data.get("name", "tool")
        out = str(data.get("output", ""))
        style = "red" if data.get("is_error") else "green"
        preview = out if len(out) <= 1200 else f"{out[:1200]}\n... [truncated]"
        console.print(Panel(preview, title=f"[{style}]Result: {name}[/{style}]", border_style=style))
    elif event_type == "compacted":
        console.print("[yellow]Context compacted.[/yellow]")
    elif event_type == "error":
        console.print(f"[bold red]Error:[/bold red] {data.get('error', '')}")
    elif event_type == "done":
        console.print("[bold green]Done.[/bold green]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
    reload: bool = typer.Option(False, help="Enable auto-reload."),
) -> None:
    """Start the FastAPI SSE backend server with Uvicorn."""
    uvicorn.run("harness.server:app", host=host, port=port, reload=reload)


async def _run_local(
    task: str,
    mode: ApprovalMode,
    cwd: Path,
    provider: str,
    model_name: str | None,
) -> None:
    def local_approve(tool_name: str, args: dict[str, Any], reason: str) -> bool:
        console.print(
            Panel(
                f"Reason: {reason}\nArgs: {json.dumps(args)}",
                title=f"[yellow]Approval Required: {tool_name}[/yellow]",
                border_style="yellow",
            )
        )
        return typer.confirm("Approve tool execution?", default=False)

    model = create_model(provider, model_name)
    middlewares = [
        TurnLimitMiddleware(),
        CostCapMiddleware(),
        StuckDetectorMiddleware(),
        AutoCompactMiddleware(model=model),
    ]
    safety = SafetyPolicy(mode=mode, cwd=cwd, approval_callback=local_approve)
    harness = BaseHarness(model=model, cwd=cwd, middlewares=middlewares, safety=safety)
    async for ev in harness.run_stream(task):
        _render_event(ev.type.value, {"turn": ev.turn, "data": ev.data})


def _run_remote(
    task: str,
    mode: ApprovalMode,
    cwd: Path,
    server: str,
    provider: str,
    model_name: str | None,
) -> None:
    base_url = server.rstrip("/")
    with httpx.Client(timeout=None) as client:
        resp = client.post(
            f"{base_url}/sessions",
            json={
                "cwd": str(cwd.resolve()),
                "approval_mode": mode.value,
                "provider": provider,
                "model_name": model_name,
            },
        )
        resp.raise_for_status()
        session_id = resp.json()["session_id"]
        console.print(f"[dim]Session: {session_id}[/dim]")

        current_event = "message"
        with client.stream(
            "POST",
            f"{base_url}/sessions/{session_id}/run",
            json={"task": task},
        ) as stream:
            stream.raise_for_status()
            for line in stream.iter_lines():
                if not line:
                    continue
                if line.startswith("event: "):
                    current_event = line[len("event: ") :].strip()
                elif line.startswith("data: "):
                    payload = json.loads(line[len("data: ") :])
                    data = payload.get("data", {})
                    if current_event == "approval_required" and data.get("pending"):
                        console.print(
                            Panel(
                                f"Reason: {data.get('reason')}\n"
                                f"Args: {json.dumps(data.get('arguments', {}))}",
                                title=f"[yellow]Approval Required: {data.get('name')}[/yellow]",
                                border_style="yellow",
                            )
                        )
                        approved = typer.confirm("Approve tool execution?", default=False)
                        app_resp = client.post(
                            f"{base_url}/sessions/{session_id}/approve",
                            json={"approved": approved},
                        )
                        app_resp.raise_for_status()
                    else:
                        _render_event(current_event, payload)


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="Coding task to execute.")],
    mode: Annotated[
        ApprovalMode, typer.Option(help="Safety approval mode.")
    ] = ApprovalMode.DEFAULT,
    cwd: Annotated[Path, typer.Option(help="Workspace directory.")] = Path("."),
    server: Annotated[
        str, typer.Option(help="FastAPI server base URL.")
    ] = "http://127.0.0.1:8000",
    local: Annotated[
        bool, typer.Option("--local", help="Run directly in-process without server.")
    ] = False,
    provider: Annotated[
        str, typer.Option(help="LLM provider: gemini, anthropic, or openai.")
    ] = "gemini",
    model: Annotated[
        str | None, typer.Option(help="Optional model name override.")
    ] = None,
) -> None:
    """Execute a task via the FastAPI SSE server or directly in-process (--local)."""
    if local:
        asyncio.run(_run_local(task, mode, cwd, provider, model))
    else:
        _run_remote(task, mode, cwd, server, provider, model)


if __name__ == "__main__":
    app()
