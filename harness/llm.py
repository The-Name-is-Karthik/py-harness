"""LLM provider protocol, real SDK adapters, and deterministic MockModel."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from harness.types import LLMResponse, Message, Role, ToolCall


@runtime_checkable
class Model(Protocol):
    """Protocol for all async LLM provider implementations."""

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Generate a completion given conversation messages and JSON tool schemas."""
        ...


class MockModel:
    """Deterministic in-memory Model for unit testing without network calls."""

    def __init__(
        self,
        responses: Sequence[LLMResponse | Callable[[list[Message], list[dict[str, Any]]], LLMResponse]],
    ) -> None:
        self._responses = list(responses)
        self._index = 0
        self.calls: list[tuple[list[Message], list[dict[str, Any]]]] = []

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Return the next scripted response and record the call arguments."""
        self.calls.append((list(messages), list(tools)))
        if self._index >= len(self._responses):
            return LLMResponse(content="", finish_reason="stop")
        item = self._responses[self._index]
        self._index += 1
        if callable(item):
            return item(messages, tools)
        return item


class GeminiModel:
    """Google GenAI (google-genai) adapter."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        return self._client

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Complete a conversation using google-genai async client."""
        from google.genai import types

        client = self._get_client()
        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in messages:
            if msg.role == Role.SYSTEM:
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == Role.USER:
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=msg.content)])
                )
            elif msg.role == Role.ASSISTANT:
                parts: list[types.Part] = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for tc in msg.tool_calls:
                    part = types.Part.from_function_call(name=tc.name, args=tc.arguments)
                    if tc.thought_signature:
                        part.thought_signature = base64.b64decode(tc.thought_signature)
                    parts.append(part)
                contents.append(types.Content(role="model", parts=parts))
            elif msg.role == Role.TOOL:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=msg.name or "tool",
                                response={"result": msg.content},
                            )
                        ],
                    )
                )

        tool_decls = [
            types.FunctionDeclaration(
                name=t["name"],
                description=t.get("description", ""),
                parameters=t.get("parameters", {"type": "object", "properties": {}}),
            )
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_parts) if system_parts else None,
            tools=[types.Tool(function_declarations=tool_decls)] if tool_decls else None,
        )

        response = await client.aio.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )

        text_chunks: list[str] = []
        parsed_calls: list[ToolCall] = []
        if response.candidates:
            candidate = response.candidates[0]
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if part.text:
                        text_chunks.append(part.text)
                    elif part.function_call:
                        fc = part.function_call
                        raw_sig = getattr(part, "thought_signature", None)
                        sig_b64 = (
                            base64.b64encode(raw_sig).decode("ascii")
                            if isinstance(raw_sig, (bytes, bytearray))
                            else None
                        )
                        parsed_calls.append(
                            ToolCall(
                                name=fc.name,
                                arguments=dict(fc.args) if fc.args else {},
                                thought_signature=sig_b64,
                            )
                        )

        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

        return LLMResponse(
            content="".join(text_chunks),
            tool_calls=parsed_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason="tool_calls" if parsed_calls else "stop",
        )


class AnthropicModel:
    """Anthropic AsyncAnthropic adapter."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 4096,
    ) -> None:
        self.model_name = model_name or os.environ.get(
            "ANTHROPIC_MODEL", "claude-sonnet-4-20250514"
        )
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.max_tokens = max_tokens
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic(api_key=self._api_key)
        return self._client

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Complete a conversation using Anthropic Messages API."""
        client = self._get_client()
        system_parts: list[str] = []
        api_messages: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == Role.SYSTEM:
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == Role.USER:
                api_messages.append({"role": "user", "content": msg.content})
            elif msg.role == Role.ASSISTANT:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                api_messages.append({"role": "assistant", "content": blocks or msg.content})
            elif msg.role == Role.TOOL:
                api_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "",
                                "content": msg.content,
                            }
                        ],
                    }
                )

        api_tools = [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "messages": api_messages,
        }
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)
        if api_tools:
            kwargs["tools"] = api_tools

        resp = await client.messages.create(**kwargs)

        text_chunks: list[str] = []
        parsed_calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_chunks.append(block.text)
            elif block.type == "tool_use":
                parsed_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=dict(block.input) if block.input else {},
                    )
                )

        usage = getattr(resp, "usage", None)
        return LLMResponse(
            content="".join(text_chunks),
            tool_calls=parsed_calls,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            finish_reason=resp.stop_reason or "stop",
        )


class OpenAIModel:
    """OpenAI AsyncOpenAI adapter."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model_name = model_name or os.environ.get("OPENAI_MODEL", "gpt-4o")
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self._api_key)
        return self._client

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Complete a conversation using OpenAI Chat Completions API."""
        client = self._get_client()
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

        resp = await client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg_out = choice.message

        parsed_calls: list[ToolCall] = []
        if msg_out.tool_calls:
            for tc in msg_out.tool_calls:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                parsed_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

        usage = getattr(resp, "usage", None)
        return LLMResponse(
            content=msg_out.content or "",
            tool_calls=parsed_calls,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            finish_reason=choice.finish_reason or "stop",
        )


def create_model(provider: str = "gemini", model_name: str | None = None) -> Model:
    """Instantiate a Model adapter by provider name ('gemini', 'anthropic', 'openai')."""
    normalized = provider.strip().lower()
    if normalized == "gemini":
        return GeminiModel(model_name=model_name)
    if normalized == "anthropic":
        return AnthropicModel(model_name=model_name)
    if normalized == "openai":
        return OpenAIModel(model_name=model_name)
    raise ValueError(f"Unsupported provider '{provider}'. Choose from: gemini, anthropic, openai.")
