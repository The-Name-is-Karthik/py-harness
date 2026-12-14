"""OpenAI-compatible adapter (also used for NVIDIA NIM)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from harness.types import INVALID_ARGS_KEY, LLMResponse, Message, Role, ToolCall


class OpenAIModel:
    """OpenAI AsyncOpenAI adapter."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model_name = model_name or os.environ.get("OPENAI_MODEL", "gpt-4o")
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._client

    def _build_request(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        api_messages: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role in (Role.SYSTEM, Role.USER):
                api_messages.append({"role": msg.role.value, "content": msg.content})
            elif msg.role == Role.ASSISTANT:
                entry: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                api_messages.append(entry)
            elif msg.role == Role.TOOL:
                api_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "content": msg.content,
                    }
                )

        api_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
        ]

        kwargs: dict[str, Any] = {"model": self.model_name, "messages": api_messages}
        if api_tools:
            kwargs["tools"] = api_tools
        return kwargs

    @staticmethod
    def _parse_arguments(raw_args: str) -> dict[str, Any]:
        try:
            parsed = json.loads(raw_args) if raw_args else {}
        except ValueError:
            parsed = None
        # Anything but a JSON object becomes a recoverable tool error, not a crash.
        return parsed if isinstance(parsed, dict) else {INVALID_ARGS_KEY: raw_args}

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Complete a conversation using OpenAI Chat Completions API."""
        resp = await self._get_client().chat.completions.create(
            **self._build_request(messages, tools)
        )
        choice = resp.choices[0]
        msg_out = choice.message
        calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=self._parse_arguments(tc.function.arguments or ""),
            )
            for tc in (msg_out.tool_calls or [])
        ]
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            content=msg_out.content or "",
            tool_calls=calls,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            finish_reason=choice.finish_reason or "stop",
        )

    async def complete_streaming(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_text: Callable[[str], None],
    ) -> LLMResponse:
        """Like `complete`, but calls `on_text` with each text delta as it arrives."""
        client = self._get_client()
        kwargs = self._build_request(messages, tools)
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
        try:
            stream = await client.chat.completions.create(**kwargs)
        except Exception as exc:
            if "stream_options" not in str(exc):
                raise
            kwargs.pop("stream_options")
            stream = await client.chat.completions.create(**kwargs)

        parts: list[str] = []
        pending: dict[int, dict[str, str]] = {}
        finish = "stop"
        usage: Any = None
        async for chunk in stream:
            usage = getattr(chunk, "usage", None) or usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if getattr(delta, "content", None):
                parts.append(delta.content)
                on_text(delta.content)
            for tc in getattr(delta, "tool_calls", None) or []:
                slot = pending.setdefault(tc.index or 0, {"id": "", "name": "", "args": ""})
                slot["id"] = tc.id or slot["id"]
                fn = getattr(tc, "function", None)
                if fn is not None:
                    slot["name"] += fn.name or ""
                    slot["args"] += fn.arguments or ""
            finish = choice.finish_reason or finish
        calls = [
            ToolCall(
                id=slot["id"] or f"call_{i}",
                name=slot["name"],
                arguments=self._parse_arguments(slot["args"]),
            )
            for i, slot in sorted(pending.items())
        ]
        return LLMResponse(
            content="".join(parts),
            tool_calls=calls,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            finish_reason=finish,
        )


NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
