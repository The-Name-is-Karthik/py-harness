"""BaseHarness async agent runtime with overridable OOP hooks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from harness.compaction import compact_messages, is_context_length_error
from harness.context import discover_context
from harness.llm import Model
from harness.middleware import Middleware, MiddlewareHaltError
from harness.safety import SafetyPolicy
from harness.skills import SkillRegistry
from harness.subagent import register_subagent_tool
from harness.tools import ToolRegistry, create_default_registry
from harness.types import EventType, HarnessEvent, HarnessState, Message, Role, ToolCall

MAX_VERIFICATION_RETRIES = 2


class BaseHarness:
    """Framework-free async coding agent runtime with overridable OOP hooks."""

    def __init__(
        self,
        model: Model,
        tools: ToolRegistry | None = None,
        cwd: str | Path = ".",
        max_turns: int = 50,
        state: HarnessState | None = None,
        middlewares: list[Middleware] | None = None,
        safety: SafetyPolicy | None = None,
        skills: SkillRegistry | None = None,
        enable_subagents: bool = True,
        subagent_depth: int = 0,
        max_subagent_depth: int = 2,
    ) -> None:
        self.model = model
        self.cwd = Path(cwd).resolve()
        custom_tools = tools is not None
        self.tools = tools if tools is not None else create_default_registry(self.cwd)
        self.max_turns = max_turns
        self.state = state if state is not None else HarnessState(cwd=str(self.cwd))
        self.middlewares: list[Middleware] = list(middlewares) if middlewares is not None else []
        self.safety = safety
        self.skills = skills if skills is not None else SkillRegistry(self.cwd)
        if skills is not None or self.skills.skills:
            self.skills.register_tool(self.tools)
        if not custom_tools and enable_subagents and subagent_depth < max_subagent_depth:
            register_subagent_tool(
                self.tools,
                model=self.model,
                cwd=self.cwd,
                safety=self.safety,
                depth=subagent_depth,
                max_depth=max_subagent_depth,
                harness_cls=type(self),
            )

    def build_system_prompt(self, state: HarnessState) -> str:
        """Build the system prompt, including AGENTS.md context and <available_skills>."""
        sections = [
            (
                "You are a precise coding assistant. "
                f"Your working directory is: {state.cwd}\n"
                "Use the provided tools to inspect files, run commands, and make minimal, "
                "correct changes."
            )
        ]
        ctx = discover_context(Path(state.cwd))
        if ctx:
            sections.append(ctx)
        if self.skills is not None:
            skills_index = self.skills.format_index()
            if skills_index:
                sections.append(skills_index)
        return "\n\n".join(sections)

    def manage_context(
        self,
        messages: list[Message],
        state: HarnessState,
    ) -> list[Message]:
        """Hook for context management/compaction before each LLM call."""
        return messages

    def on_tool_error(
        self,
        tool_name: str,
        args: dict[str, Any],
        error: str,
        state: HarnessState,
    ) -> str:
        """Hook called when a tool invocation raises an exception."""
        msg = f"Tool '{tool_name}' failed: {error}"
        state.errors.append(msg)
        return msg

    def verify_before_finish(
        self,
        messages: list[Message],
        state: HarnessState,
    ) -> str | None:
        """Hook called before finishing; return feedback string to continue loop."""
        return None

    async def _execute_one(self, tc: ToolCall) -> tuple[ToolCall, str, bool]:
        """Execute a single tool call, routing exceptions through on_tool_error."""
        try:
            output = await self.tools.execute(tc.name, tc.arguments)
            return tc, output, False
        except Exception as exc:  # noqa: BLE001 - route any tool failure through on_tool_error
            err_msg = self.on_tool_error(tc.name, tc.arguments, str(exc), self.state)
            return tc, err_msg, True

    def _partition_tool_calls(
        self,
        tool_calls: list[ToolCall],
    ) -> list[tuple[bool, list[ToolCall]]]:
        """Group consecutive read-only tool calls for parallel execution."""
        batches: list[tuple[bool, list[ToolCall]]] = []
        for tc in tool_calls:
            ro = self.tools.is_read_only(tc.name)
            if ro and batches and batches[-1][0]:
                batches[-1][1].append(tc)
            else:
                batches.append((ro, [tc]))
        return batches

    async def _complete_with_reactive_compaction(
        self,
        messages: list[Message],
        turn: int,
    ) -> tuple[Any, list[Message], HarnessEvent | None]:
        """Call model.complete, compacting and retrying once on context-length overflow."""
        try:
            resp = await self.model.complete(messages, self.tools.schemas())
            return resp, messages, None
        except Exception as exc:
            if not is_context_length_error(exc):
                raise
            compacted, did_compact = await compact_messages(messages, self.model, force=True)
            if not did_compact:
                raise
            event = HarnessEvent(type=EventType.COMPACTED, turn=turn, data={"reactive": True})
            resp = await self.model.complete(compacted, self.tools.schemas())
            return resp, compacted, event

    async def run_stream(self, task: str) -> AsyncIterator[HarnessEvent]:
        """Run the agent loop, yielding typed HarnessEvent objects."""
        system_prompt = self.build_system_prompt(self.state)
        messages: list[Message] = [
            Message(role=Role.SYSTEM, content=system_prompt),
            Message(role=Role.USER, content=task),
        ]
        verification_retries = 0
        final_text = ""

        while self.state.turn_count < self.max_turns:
            self.state.turn_count += 1
            turn = self.state.turn_count
            yield HarnessEvent(type=EventType.TURN_START, turn=turn)

            messages = self.manage_context(messages, self.state)
            try:
                for mw in self.middlewares:
                    messages = await mw.before_turn(messages, self.state)
            except MiddlewareHaltError as exc:
                err = str(exc)
                self.state.errors.append(err)
                yield HarnessEvent(type=EventType.ERROR, turn=turn, data={"error": err})
                yield HarnessEvent(
                    type=EventType.DONE,
                    turn=turn,
                    data={"final_text": final_text, "reason": "middleware_halt"},
                )
                return

            if self.state.metadata.pop("_compacted", False):
                yield HarnessEvent(type=EventType.COMPACTED, turn=turn, data={"reactive": False})

            response, messages, reactive_event = await self._complete_with_reactive_compaction(
                messages, turn
            )
            if reactive_event is not None:
                yield reactive_event

            self.state.total_tokens += response.input_tokens + response.output_tokens
            self.state.total_cost_usd += response.cost_usd

            if response.content:
                final_text = response.content
                yield HarnessEvent(
                    type=EventType.TEXT_DELTA,
                    turn=turn,
                    data={"text": response.content},
                )

            messages.append(
                Message(
                    role=Role.ASSISTANT,
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            if response.tool_calls:
                for is_ro_batch, batch in self._partition_tool_calls(response.tool_calls):
                    allowed_batch: list[ToolCall] = []
                    denied_results: dict[str, tuple[ToolCall, str, bool]] = {}

                    for tc in batch:
                        if self.safety is not None:
                            check = await self.safety.check_tool(
                                tc.name,
                                tc.arguments,
                                is_read_only=self.tools.is_read_only(tc.name),
                            )
                            if check.approval_requested:
                                yield HarnessEvent(
                                    type=EventType.APPROVAL_REQUIRED,
                                    turn=turn,
                                    data={
                                        "tool_call_id": tc.id,
                                        "name": tc.name,
                                        "arguments": tc.arguments,
                                        "allowed": check.allowed,
                                        "reason": check.reason,
                                    },
                                )
                            if not check.allowed:
                                err_msg = self.on_tool_error(
                                    tc.name,
                                    tc.arguments,
                                    check.reason or "Denied by safety policy",
                                    self.state,
                                )
                                denied_results[tc.id] = (tc, err_msg, True)
                                continue
                        allowed_batch.append(tc)

                    for tc in allowed_batch:
                        yield HarnessEvent(
                            type=EventType.TOOL_START,
                            turn=turn,
                            data={
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "arguments": tc.arguments,
                                "parallel": is_ro_batch and len(allowed_batch) > 1,
                            },
                        )

                    if is_ro_batch and len(allowed_batch) > 1:
                        exec_results = await asyncio.gather(
                            *(self._execute_one(tc) for tc in allowed_batch)
                        )
                    else:
                        exec_results = [await self._execute_one(tc) for tc in allowed_batch]

                    exec_map = {tc.id: (tc, out, err) for tc, out, err in exec_results}
                    ordered_results = [
                        denied_results[tc.id] if tc.id in denied_results else exec_map[tc.id]
                        for tc in batch
                    ]

                    for tc, output, is_error in ordered_results:
                        try:
                            for mw in self.middlewares:
                                output = await mw.after_tool(tc, output, self.state)
                        except MiddlewareHaltError as exc:
                            err = str(exc)
                            self.state.errors.append(err)
                            yield HarnessEvent(type=EventType.ERROR, turn=turn, data={"error": err})
                            yield HarnessEvent(
                                type=EventType.DONE,
                                turn=turn,
                                data={"final_text": final_text, "reason": "middleware_halt"},
                            )
                            return

                        self.state.tool_history.append(
                            {
                                "turn": turn,
                                "name": tc.name,
                                "arguments": tc.arguments,
                                "is_error": is_error,
                            }
                        )
                        messages.append(
                            Message(
                                role=Role.TOOL,
                                content=output,
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )
                        yield HarnessEvent(
                            type=EventType.TOOL_END,
                            turn=turn,
                            data={
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "output": output,
                                "is_error": is_error,
                            },
                        )
                continue

            if verification_retries < MAX_VERIFICATION_RETRIES:
                feedback = self.verify_before_finish(messages, self.state)
                if feedback:
                    verification_retries += 1
                    messages.append(Message(role=Role.USER, content=feedback))
                    continue

            yield HarnessEvent(
                type=EventType.DONE,
                turn=turn,
                data={
                    "final_text": final_text,
                    "verification_retries": verification_retries,
                },
            )
            return

        err = f"Reached max_turns ({self.max_turns}) without completion."
        self.state.errors.append(err)
        yield HarnessEvent(type=EventType.ERROR, turn=self.state.turn_count, data={"error": err})
        yield HarnessEvent(
            type=EventType.DONE,
            turn=self.state.turn_count,
            data={"final_text": final_text, "reason": "max_turns"},
        )

    async def run(self, task: str) -> tuple[str, HarnessState]:
        """Execute a task to completion and return (final_text, state)."""
        final_text = ""
        async for event in self.run_stream(task):
            if event.type == EventType.TEXT_DELTA:
                final_text = str(event.data.get("text", final_text))
            elif event.type == EventType.DONE:
                final_text = str(event.data.get("final_text", final_text))
        return final_text, self.state
