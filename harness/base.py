"""BaseHarness async agent runtime with overridable OOP hooks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from harness.browser import register_browser_tool
from harness.checkpoint import CheckpointStore
from harness.compaction import compact_messages, is_context_length_error
from harness.context import discover_context
from harness.executor import execute_tool_calls
from harness.llm import Model
from harness.middleware import Middleware, MiddlewareHaltError
from harness.plan import register_plan_tool
from harness.process import ProcessManager, register_process_tools
from harness.prompt import WORKFLOW_GUIDE, environment_note
from harness.safety import SafetyPolicy
from harness.skills import SkillRegistry
from harness.subagent import register_subagent_tool
from harness.todo import register_todo_tool
from harness.tools import ToolRegistry, create_default_registry
from harness.types import EventType, HarnessEvent, HarnessState, Message, Role, ToolCall
from harness.webfetch import register_web_fetch_tool

MAX_VERIFICATION_RETRIES = 2
SELF_CHECK_FEEDBACK = (
    "You changed files but have not run anything since your last edit. Before finishing, run the "
    "code (the tests if there are any, otherwise a short script) and check EVERY requirement in "
    "the task, including edge cases and error cases, against exact names and signatures. "
    "Fix whatever fails; if everything already passes, reply with a brief summary."
)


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
        self_check: bool = False,
        stream_text: bool = False,
        plan_first: bool = False,
    ) -> None:
        self.model = model
        self.self_check = self_check
        self.stream_text = stream_text
        self.plan_first = plan_first
        self.checkpoints = CheckpointStore(Path(cwd).resolve())
        self.cwd = Path(cwd).resolve()
        custom_tools = tools is not None
        self.tools = tools if tools is not None else create_default_registry(self.cwd)
        self.max_turns = max_turns
        self.state = state if state is not None else HarnessState(cwd=str(self.cwd))
        self.messages: list[Message] = []
        self.middlewares: list[Middleware] = list(middlewares) if middlewares is not None else []
        self.safety = safety
        self.skills = skills if skills is not None else SkillRegistry(self.cwd)
        self.processes = ProcessManager(self.cwd)
        if not custom_tools:
            register_todo_tool(self.tools, lambda: self.state)
            register_process_tools(self.tools, self.processes)
            if plan_first:
                register_plan_tool(self.tools, lambda: self.state)
            register_browser_tool(self.tools, self.cwd)
            register_web_fetch_tool(self.tools)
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
                "You are a precise coding assistant. Use the provided tools to inspect files, "
                "run commands, and make minimal, correct changes."
            ),
            environment_note(state.cwd),
            WORKFLOW_GUIDE,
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
        """Hook called before finishing; return feedback string to continue loop.

        With `self_check` on, a run that edited files but never executed anything afterwards is
        sent back once to test its work against every requirement.
        """
        if self.self_check and self._has_unchecked_edits():
            return SELF_CHECK_FEEDBACK
        return None

    def _has_unchecked_edits(self) -> bool:
        """True if the latest file edit has no later `bash` call (nothing was run to check it)."""
        if self.state.metadata.get("self_check_nudged"):
            return False
        last_edit = last_run = -1
        for idx, entry in enumerate(self.state.tool_history):
            if entry["turn"] <= int(self.state.metadata.get("run_start_turn", 0)):
                continue
            if entry["name"] in {"write_file", "search_replace"} and not entry["is_error"]:
                last_edit = idx
            elif entry["name"] == "bash":
                last_run = idx
        if last_edit > last_run:
            self.state.metadata["self_check_nudged"] = True
            return True
        return False

    async def _complete_with_reactive_compaction(
        self,
        messages: list[Message],
        turn: int,
        on_text: Callable[[str], None] | None = None,
    ) -> tuple[Any, list[Message], HarnessEvent | None]:
        """Call the model (streaming text if possible), compacting once on context overflow."""
        stream = getattr(self.model, "complete_streaming", None) if on_text else None

        async def call(msgs: list[Message]) -> Any:
            if stream is not None and on_text is not None:
                return await stream(msgs, self.tools.schemas(), on_text)
            return await self.model.complete(msgs, self.tools.schemas())

        try:
            return await call(messages), messages, None
        except Exception as exc:
            if not is_context_length_error(exc):
                raise
            compacted, did_compact = await compact_messages(messages, self.model, force=True)
            if not did_compact:
                raise
            event = HarnessEvent(type=EventType.COMPACTED, turn=turn, data={"reactive": True})
            return await call(compacted), compacted, event

    async def _model_call(
        self, messages: list[Message], turn: int
    ) -> AsyncIterator[HarnessEvent | tuple[Any, list[Message]]]:
        """Run one model call, yielding live text deltas, then `(response, messages)`."""
        queue: asyncio.Queue[str] = asyncio.Queue()
        sink = queue.put_nowait if self.stream_text else None
        task = asyncio.ensure_future(self._complete_with_reactive_compaction(messages, turn, sink))
        try:
            while not task.done():
                getter = asyncio.ensure_future(queue.get())
                await asyncio.wait({task, getter}, return_when=asyncio.FIRST_COMPLETED)
                if getter.done():
                    yield self._delta_event(turn, getter.result())
                else:
                    getter.cancel()
            while not queue.empty():
                yield self._delta_event(turn, queue.get_nowait())
            response, messages, reactive_event = task.result()
        finally:
            if not task.done():
                task.cancel()
        if reactive_event is not None:
            yield reactive_event
        yield response, messages

    @staticmethod
    def _delta_event(turn: int, text: str) -> HarnessEvent:
        return HarnessEvent(
            type=EventType.TEXT_DELTA, turn=turn, data={"text": text, "delta": True}
        )

    def _note_file_change(self, tc: ToolCall) -> None:
        """Track files written through write_file/search_replace (bash edits are not tracked)."""
        if tc.name not in {"write_file", "search_replace"}:
            return
        raw = str(tc.arguments.get("path") or tc.arguments.get("file_path") or "")
        if not raw:
            return
        path = Path(raw)
        full = path if path.is_absolute() else self.cwd / path
        try:
            shown = full.resolve().relative_to(self.cwd).as_posix()
        except ValueError:
            shown = str(full)
        changed: list[str] = self.state.metadata.setdefault("files_changed", [])
        if shown not in changed:
            changed.append(shown)

    def _files_changed(self) -> list[str]:
        return list(self.state.metadata.get("files_changed", []))

    def _repair_dangling_tool_calls(self) -> None:
        """Close tool calls left unanswered by an interrupted run so history stays valid."""
        answered = {m.tool_call_id for m in self.messages if m.role == Role.TOOL}
        for msg in reversed(self.messages):
            if msg.role == Role.ASSISTANT and msg.tool_calls:
                for tc in msg.tool_calls:
                    if tc.id not in answered:
                        self.messages.append(
                            Message(
                                role=Role.TOOL,
                                content="(tool call was interrupted before it finished)",
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )
                return

    def undo(self) -> list[str]:
        """Revert the files edited (via write_file/search_replace) in the last run that changed any."""
        return self.checkpoints.undo_last_run()

    def _halt_events(self, exc: MiddlewareHaltError, turn: int, final_text: str) -> list[HarnessEvent]:
        """ERROR + DONE events emitted when a middleware halts the run."""
        err = str(exc)
        self.state.errors.append(err)
        return [
            HarnessEvent(type=EventType.ERROR, turn=turn, data={"error": err}),
            HarnessEvent(
                type=EventType.DONE,
                turn=turn,
                data={
                    "final_text": final_text,
                    "reason": "middleware_halt",
                    "files_changed": self._files_changed(),
                },
            ),
        ]

    def _begin_run(self, task: str) -> list[Message]:
        """Start a new user turn, continuing the existing conversation if there is one."""
        system = Message(role=Role.SYSTEM, content=self.build_system_prompt(self.state))
        if self.messages and self.messages[0].role == Role.SYSTEM:
            self.messages[0] = system
        else:
            self.messages.insert(0, system)
        self._repair_dangling_tool_calls()
        self.messages.append(Message(role=Role.USER, content=task))
        self.state.metadata["run_start_turn"] = self.state.turn_count
        self.state.metadata["files_changed"] = []
        self.state.metadata["self_check_nudged"] = False
        self.state.metadata["plan_approved"] = False
        self.checkpoints.begin_run()
        return self.messages

    async def run_stream(self, task: str) -> AsyncIterator[HarnessEvent]:
        """Run one user turn (continuing prior history), yielding typed HarnessEvent objects."""
        messages = self._begin_run(task)
        start_turn = self.state.turn_count
        verification_retries = 0
        final_text = ""

        while self.state.turn_count - start_turn < self.max_turns:
            self.state.turn_count += 1
            turn = self.state.turn_count
            yield HarnessEvent(type=EventType.TURN_START, turn=turn)

            messages = self.manage_context(messages, self.state)
            self.messages = messages
            try:
                for mw in self.middlewares:
                    messages = await mw.before_turn(messages, self.state)
                self.messages = messages
            except MiddlewareHaltError as exc:
                for event in self._halt_events(exc, turn, final_text):
                    yield event
                return

            if self.state.metadata.pop("_compacted", False):
                yield HarnessEvent(type=EventType.COMPACTED, turn=turn, data={"reactive": False})

            response: Any = None
            streamed = False
            async for item in self._model_call(messages, turn):
                if isinstance(item, HarnessEvent):
                    streamed = streamed or bool(item.data.get("delta"))
                    yield item
                else:
                    response, messages = item
            self.messages = messages

            self.state.total_tokens += response.input_tokens + response.output_tokens
            self.state.total_cost_usd += response.cost_usd

            if response.content:
                final_text = response.content
            if response.content and not streamed:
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
                try:
                    async for event in execute_tool_calls(self, response.tool_calls, messages, turn):
                        yield event
                except MiddlewareHaltError as exc:
                    for event in self._halt_events(exc, turn, final_text):
                        yield event
                    return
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
                    "files_changed": self._files_changed(),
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
            data={
                "final_text": final_text,
                "reason": "max_turns",
                "files_changed": self._files_changed(),
            },
        )

    async def run(self, task: str) -> tuple[str, HarnessState]:
        """Execute a task to completion and return (final_text, state)."""
        final_text = ""
        async for event in self.run_stream(task):
            if event.type == EventType.TEXT_DELTA and not event.data.get("delta"):
                final_text = str(event.data.get("text", final_text))
            elif event.type == EventType.DONE:
                final_text = str(event.data.get("final_text", final_text))
        return final_text, self.state
