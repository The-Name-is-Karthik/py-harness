"""FastAPI HTTP + SSE streaming server with interactive /approve handshake."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from harness.base import BaseHarness
from harness.llm import Model, create_model
from harness.middleware import default_middlewares
from harness.retry import RetryingModel
from harness.safety import ApprovalMode, SafetyPolicy
from harness.storage import SessionStore
from harness.types import EventType, HarnessEvent, HarnessState
from harness.variants import resolve_harness_class


class CreateSessionRequest(BaseModel):
    cwd: str = "."
    approval_mode: ApprovalMode = ApprovalMode.DEFAULT
    harness_class: str = "BaseHarness"
    provider: str = "gemini"
    model_name: str | None = None
    plan_first: bool = False


class CreateSessionResponse(BaseModel):
    session_id: str
    cwd: str
    approval_mode: ApprovalMode
    harness_class: str
    status: str


class RunTaskRequest(BaseModel):
    task: str = Field(min_length=1)


class ApproveRequest(BaseModel):
    approved: bool


@dataclass(slots=True)
class _PendingApproval:
    event: asyncio.Event
    approved: bool = False


@dataclass(slots=True)
class _ActiveSession:
    session_id: str
    cwd: Path
    approval_mode: ApprovalMode
    harness_class: str
    provider: str = "gemini"
    model_name: str | None = None
    plan_first: bool = False
    harness: BaseHarness | None = None
    queue: asyncio.Queue[HarnessEvent | None] | None = None
    producer: asyncio.Task[None] | None = None
    pending_approval: _PendingApproval | None = None

    @property
    def running(self) -> bool:
        return self.producer is not None and not self.producer.done()


def create_app(
    store: SessionStore | None = None,
    model_factory: Callable[[], Model] | None = None,
) -> FastAPI:
    """Create a FastAPI application wired to SessionStore and a Model factory."""
    app = FastAPI(title="py-harness", version="0.1.0")
    session_store = store if store is not None else SessionStore("sessions.db")
    active_sessions: dict[str, _ActiveSession] = {}

    def _get_active(session_id: str) -> _ActiveSession:
        session = active_sessions.get(session_id)
        if session is not None:
            return session
        persisted = session_store.get_session(session_id)
        if persisted is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        session = _ActiveSession(
            session_id=session_id,
            cwd=Path(persisted["cwd"]),
            approval_mode=ApprovalMode(persisted["approval_mode"]),
            harness_class=persisted["harness_class"],
        )
        active_sessions[session_id] = session
        return session

    def _build_harness(session: _ActiveSession) -> BaseHarness:
        """Create the session's harness once; it keeps its conversation between runs."""

        async def approval_cb(tool_name: str, args: dict[str, Any], reason: str) -> bool:
            pending = _PendingApproval(event=asyncio.Event())
            session.pending_approval = pending
            if session.queue is not None:
                await session.queue.put(
                    HarnessEvent(
                        type=EventType.APPROVAL_REQUIRED,
                        turn=harness.state.turn_count,
                        data={
                            "name": tool_name,
                            "arguments": args,
                            "reason": reason,
                            "pending": True,
                        },
                    )
                )
            await pending.event.wait()
            session.pending_approval = None
            return pending.approved

        model = (
            model_factory()
            if model_factory is not None
            else RetryingModel(create_model(session.provider, session.model_name))
        )
        harness = resolve_harness_class(session.harness_class)(
            model=model,
            cwd=session.cwd,
            state=HarnessState(session_id=session.session_id, cwd=str(session.cwd)),
            middlewares=default_middlewares(model),
            self_check=True,
            stream_text=True,
            plan_first=session.plan_first,
            safety=SafetyPolicy(
                mode=session.approval_mode, cwd=session.cwd, approval_callback=approval_cb
            ),
        )
        harness.messages = session_store.load_messages(session.session_id)
        return harness

    @app.post("/sessions", response_model=CreateSessionResponse)
    async def create_session(body: CreateSessionRequest) -> CreateSessionResponse:
        try:
            resolve_harness_class(body.harness_class)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        session_id = uuid.uuid4().hex[:16]
        resolved_cwd = Path(body.cwd).resolve()
        session_store.create_session(
            session_id,
            harness_class=body.harness_class,
            cwd=str(resolved_cwd),
            approval_mode=body.approval_mode.value,
            status="created",
        )
        active_sessions[session_id] = _ActiveSession(
            session_id=session_id,
            cwd=resolved_cwd,
            approval_mode=body.approval_mode,
            harness_class=body.harness_class,
            provider=body.provider,
            model_name=body.model_name,
            plan_first=body.plan_first,
        )
        return CreateSessionResponse(
            session_id=session_id,
            cwd=str(resolved_cwd),
            approval_mode=body.approval_mode,
            harness_class=body.harness_class,
            status="created",
        )

    @app.get("/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        data = session_store.get_session(session_id)
        if data is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return data

    @app.post("/sessions/{session_id}/approve")
    async def approve_tool(session_id: str, body: ApproveRequest) -> dict[str, Any]:
        session = active_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        pending = session.pending_approval
        if pending is None:
            raise HTTPException(status_code=409, detail="No pending approval for this session.")
        pending.approved = body.approved
        pending.event.set()
        return {"status": "resolved", "approved": body.approved}

    @app.post("/sessions/{session_id}/cancel")
    async def cancel_run(session_id: str) -> dict[str, Any]:
        session = active_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        if not session.running:
            raise HTTPException(status_code=409, detail="No run in progress for this session.")
        if session.pending_approval is not None:
            session.pending_approval.approved = False
            session.pending_approval.event.set()
        assert session.producer is not None
        session.producer.cancel()
        return {"status": "cancelling"}

    @app.post("/sessions/{session_id}/undo")
    async def undo_run(session_id: str) -> dict[str, Any]:
        session = _get_active(session_id)
        if session.running:
            raise HTTPException(status_code=409, detail="A run is in progress for this session.")
        harness = session.harness or _build_harness(session)
        session.harness = harness
        return {"reverted": harness.undo()}

    @app.post("/sessions/{session_id}/run")
    async def run_session(session_id: str, body: RunTaskRequest) -> StreamingResponse:
        session = _get_active(session_id)
        if session.running:
            raise HTTPException(status_code=409, detail="A run is already in progress.")
        if session.harness is None:
            session.harness = _build_harness(session)
        harness = session.harness
        event_queue: asyncio.Queue[HarnessEvent | None] = asyncio.Queue()
        session.queue = event_queue
        session_store.update_session(session_id, status="running")

        async def produce() -> None:
            final_status = "completed"
            try:
                async for ev in harness.run_stream(body.task):
                    await event_queue.put(ev)
            except asyncio.CancelledError:
                final_status = "cancelled"
                await event_queue.put(
                    HarnessEvent(
                        type=EventType.ERROR,
                        turn=harness.state.turn_count,
                        data={"error": "Run cancelled."},
                    )
                )
            except Exception as exc:  # noqa: BLE001 - surface runtime error over SSE
                final_status = "error"
                await event_queue.put(
                    HarnessEvent(
                        type=EventType.ERROR,
                        turn=harness.state.turn_count,
                        data={"error": str(exc)},
                    )
                )
            finally:
                session_store.save_messages(session_id, harness.messages)
                session_store.update_session(
                    session_id,
                    status=final_status,
                    total_cost_usd=harness.state.total_cost_usd,
                )
                await event_queue.put(None)

        session.producer = asyncio.create_task(produce())
        producer_task = session.producer

        async def event_stream() -> AsyncIterator[str]:
            seq = len(session_store.get_session(session_id)["events"])  # type: ignore[index]
            try:
                while True:
                    ev = await event_queue.get()
                    if ev is None:
                        break
                    seq += 1
                    session_store.append_event(session_id, seq, ev)
                    yield f"event: {ev.type.value}\ndata: {ev.model_dump_json()}\n\n"
            finally:
                if not producer_task.done():
                    producer_task.cancel()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


app = create_app()
