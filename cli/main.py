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
from harness.middleware import default_middlewares
from harness.retry import RetryingModel
from harness.safety import ApprovalMode, SafetyPolicy
from harness.verify import VerifiedHarness, detect_test_command

app = typer.Typer(name="py-harness", help="py-harness coding agent CLI and server.")
console = Console()


_mid_line = False  # True while streamed text deltas have left the cursor mid-line


def _render_event(event_type: str, payload: dict[str, Any]) -> None:
    global _mid_line
    turn = payload.get("turn", 0)
    data = payload.get("data", {})

    is_delta = event_type == "text_delta" and data.get("delta")
    if _mid_line and not is_delta:
        console.print()
        _mid_line = False
    if is_delta:
        console.print(data.get("text", ""), end="", markup=False, highlight=False)
        _mid_line = True
        return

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
        changed = data.get("files_changed") or []
        if changed:
            console.print("[dim]Files changed: " + ", ".join(changed) + "[/dim]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
    reload: bool = typer.Option(False, help="Enable auto-reload."),
) -> None:
    """Start the FastAPI SSE backend server with Uvicorn."""
    uvicorn.run("harness.server:app", host=host, port=port, reload=reload)


def _build_local_harness(
    mode: ApprovalMode,
    cwd: Path,
    provider: str,
    model_name: str | None,
    approve: Any,
    verify_cmd: str | None = None,
    plan_first: bool = False,
) -> BaseHarness:
    model = RetryingModel(create_model(provider, model_name))
    safety = SafetyPolicy(mode=mode, cwd=cwd, approval_callback=approve)
    if verify_cmd:
        command = detect_test_command(cwd) if verify_cmd == "auto" else verify_cmd
        if command:
            return VerifiedHarness(
                model=model,
                cwd=cwd,
                middlewares=default_middlewares(model),
                safety=safety,
                verify_command=command,
                self_check=True,
                stream_text=True,
                plan_first=plan_first,
            )
    return BaseHarness(
        model=model,
        cwd=cwd,
        middlewares=default_middlewares(model),
        safety=safety,
        self_check=True,
        stream_text=True,
        plan_first=plan_first,
    )


def _local_approve(tool_name: str, args: dict[str, Any], reason: str) -> bool:
    console.print(
        Panel(
            f"Reason: {reason}\nArgs: {json.dumps(args)}",
            title=f"[yellow]Approval Required: {tool_name}[/yellow]",
            border_style="yellow",
        )
    )
    return typer.confirm("Approve tool execution?", default=False)


async def _run_local(
    task: str,
    mode: ApprovalMode,
    cwd: Path,
    provider: str,
    model_name: str | None,
    verify_cmd: str | None = None,
    plan_first: bool = False,
) -> None:
    harness = _build_local_harness(
        mode, cwd, provider, model_name, _local_approve, verify_cmd, plan_first
    )
    async for ev in harness.run_stream(task):
        _render_event(ev.type.value, {"turn": ev.turn, "data": ev.data})


def _create_remote_session(
    client: httpx.Client,
    base_url: str,
    mode: ApprovalMode,
    cwd: Path,
    provider: str,
    model_name: str | None,
) -> str:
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
    session_id = str(resp.json()["session_id"])
    console.print(f"[dim]Session: {session_id}[/dim]")
    return session_id


def _stream_remote_turn(client: httpx.Client, base_url: str, session_id: str, task: str) -> None:
    current_event = "message"
    with client.stream(
        "POST", f"{base_url}/sessions/{session_id}/run", json={"task": task}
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
                    client.post(
                        f"{base_url}/sessions/{session_id}/approve",
                        json={"approved": approved},
                    ).raise_for_status()
                else:
                    _render_event(current_event, payload)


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
        session_id = _create_remote_session(client, base_url, mode, cwd, provider, model_name)
        _stream_remote_turn(client, base_url, session_id, task)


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
        str, typer.Option(help="LLM provider: gemini, anthropic, openai or nvidia.")
    ] = "gemini",
    model: Annotated[
        str | None, typer.Option(help="Optional model name override.")
    ] = None,
    verify: Annotated[
        str | None,
        typer.Option(help="Local mode: command to run before finishing ('auto' detects tests)."),
    ] = None,
    plan_first: Annotated[
        bool,
        typer.Option("--plan-first", help="Local mode: require an approved plan before any edits."),
    ] = False,
) -> None:
    """Execute a task via the FastAPI SSE server or directly in-process (--local)."""
    if local:
        asyncio.run(_run_local(task, mode, cwd, provider, model, verify, plan_first))
    else:
        _run_remote(task, mode, cwd, server, provider, model)


async def _chat_local(
    mode: ApprovalMode,
    cwd: Path,
    provider: str,
    model_name: str | None,
    verify_cmd: str | None = None,
    plan_first: bool = False,
) -> None:
    harness = _build_local_harness(
        mode, cwd, provider, model_name, _local_approve, verify_cmd, plan_first
    )
    while True:
        try:
            line = await asyncio.to_thread(typer.prompt, "you", prompt_suffix=" > ")
        except (EOFError, KeyboardInterrupt, typer.Abort):
            break
        line = line.strip()
        if line in {"/exit", "/quit"}:
            break
        if line == "/undo":
            restored = harness.undo()
            console.print(
                f"[dim]Reverted: {', '.join(restored)}[/dim]" if restored else "[dim]Nothing to undo.[/dim]"
            )
            continue
        if line == "/reset":
            harness.messages = []
            console.print("[dim]Conversation cleared.[/dim]")
            continue
        if not line:
            continue
        async for ev in harness.run_stream(line):
            _render_event(ev.type.value, {"turn": ev.turn, "data": ev.data})
    console.print(
        f"[dim]{harness.state.turn_count} turns, {harness.state.total_tokens} tokens.[/dim]"
    )


@app.command()
def chat(
    mode: Annotated[
        ApprovalMode, typer.Option(help="Safety approval mode.")
    ] = ApprovalMode.DEFAULT,
    cwd: Annotated[Path, typer.Option(help="Workspace directory.")] = Path("."),
    server: Annotated[
        str, typer.Option(help="FastAPI server base URL.")
    ] = "http://127.0.0.1:8000",
    local: Annotated[
        bool, typer.Option("--local", help="Run in-process without a server.")
    ] = False,
    provider: Annotated[
        str, typer.Option(help="LLM provider: gemini, anthropic, openai or nvidia.")
    ] = "gemini",
    model: Annotated[str | None, typer.Option(help="Optional model name override.")] = None,
    verify: Annotated[
        str | None,
        typer.Option(help="Local mode: command to run before finishing ('auto' detects tests)."),
    ] = None,
    plan_first: Annotated[
        bool,
        typer.Option("--plan-first", help="Local mode: require an approved plan before any edits."),
    ] = False,
) -> None:
    """Interactive multi-turn session (/undo reverts the last run's file edits, /reset clears history, /exit quits)."""
    if local:
        asyncio.run(_chat_local(mode, cwd, provider, model, verify, plan_first))
        return
    base_url = server.rstrip("/")
    with httpx.Client(timeout=None) as client:
        session_id = _create_remote_session(client, base_url, mode, cwd, provider, model)
        while True:
            try:
                line = typer.prompt("you", prompt_suffix=" > ").strip()
            except (EOFError, KeyboardInterrupt, typer.Abort):
                break
            if line in {"/exit", "/quit"}:
                break
            if line:
                _stream_remote_turn(client, base_url, session_id, line)


if __name__ == "__main__":
    app()
