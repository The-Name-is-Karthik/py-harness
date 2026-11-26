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
from harness.middleware import (
    AutoCompactMiddleware,
    CostCapMiddleware,
    StuckDetectorMiddleware,
    TurnLimitMiddleware,
)
from harness.safety import ApprovalMode, SafetyPolicy
from harness.storage import SessionStore
from harness.types import EventType, HarnessEvent, HarnessState


class CreateSessionRequest(BaseModel):
    cwd: str = "."
    approval_mode: ApprovalMode = ApprovalMode.DEFAULT
    harness_class: str = "BaseHarness"
    provider: str = "gemini"
    model_name: str | None = None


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
    pending_approval: _PendingApproval | None = None


def create_app(
    store: SessionStore | None = None,
    model_factory: Callable[[], Model] | None = None,
) -> FastAPI:
    """Create a FastAPI application wired to SessionStore and a Model factory."""
    app = FastAPI(title="py-harness", version="0.1.0")
    session_store = store if store is not None else SessionStore("sessions.db")
    active_sessions: dict[str, _ActiveSession] = {}

    @app.post("/sessions", response_model=CreateSessionResponse)
    async def create_session(body: CreateSessionRequest) -> CreateSessionResponse:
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

    @app.post("/sessions/{session_id}/run")
    async def run_session(session_id: str, body: RunTaskRequest) -> StreamingResponse:
        session = active_sessions.get(session_id)
        if session is None:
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

        event_queue: asyncio.Queue[HarnessEvent | None] = asyncio.Queue()
        harness_state = HarnessState(session_id=session_id, cwd=str(session.cwd))

        async def approval_cb(tool_name: str, args: dict[str, Any], reason: str) -> bool:
            pending = _PendingApproval(event=asyncio.Event())
            session.pending_approval = pending
            await event_queue.put(
                HarnessEvent(
                    type=EventType.APPROVAL_REQUIRED,
                    turn=harness_state.turn_count,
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

        safety = SafetyPolicy(
            mode=session.approval_mode,
            cwd=session.cwd,
            approval_callback=approval_cb,
        )
        model = (
            model_factory()
            if model_factory is not None
            else create_model(session.provider, session.model_name)
        )
        middlewares = [
            TurnLimitMiddleware(),
            CostCapMiddleware(),
            StuckDetectorMiddleware(),
            AutoCompactMiddleware(model=model),
        ]
        harness = BaseHarness(
            model=model,
            cwd=session.cwd,
            state=harness_state,
            middlewares=middlewares,
            safety=safety,
        )
        session_store.update_session(session_id, status="running")

        async def produce() -> None:
            final_status = "completed"
            try:
                async for ev in harness.run_stream(body.task):
                    await event_queue.put(ev)
            except Exception as exc:  # noqa: BLE001 - surface runtime error over SSE
                final_status = "error"
                await event_queue.put(
                    HarnessEvent(
                        type=EventType.ERROR,
                        turn=harness_state.turn_count,
                        data={"error": str(exc)},
                    )
                )
            finally:
                session_store.update_session(
                    session_id,
                    status=final_status,
                    total_cost_usd=harness_state.total_cost_usd,
                )
                await event_queue.put(None)

        producer_task = asyncio.create_task(produce())

        async def event_stream() -> AsyncIterator[str]:
            seq = 0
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
