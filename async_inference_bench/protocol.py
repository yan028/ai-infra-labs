"""OpenAI-compatible Chat Completion & SSE protocol primitives.

Uses stdlib dataclasses + strict type annotations so the core lab runs with
zero third-party dependencies while mirroring the exact wire format used by
vLLM, SGLang, OpenAI, and Kubernetes Gateway API Inference Extension.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class ChatCompletionRequest:
    model: str
    messages: tuple[ChatMessage, ...]
    max_tokens: int = 32
    stream: bool = True
    temperature: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ChatCompletionRequest:
        raw_messages = payload.get("messages", [])
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("'messages' must be a non-empty list")

        messages = tuple(
            ChatMessage(role=str(m["role"]), content=str(m["content"]))
            for m in raw_messages
        )
        max_tokens = int(payload.get("max_tokens", 32))
        if max_tokens <= 0 or max_tokens > 4096:
            raise ValueError("'max_tokens' must be between 1 and 4096")

        return cls(
            model=str(payload.get("model", "mock-llama-8b")),
            messages=messages,
            max_tokens=max_tokens,
            stream=bool(payload.get("stream", True)),
            temperature=float(payload.get("temperature", 0.0)),
        )

    def full_prompt_text(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)


@dataclass(frozen=True, slots=True)
class UsageStats:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(slots=True)
class StreamContext:
    request_id: str = field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    created: int = field(default_factory=lambda: int(time.time()))


def format_sse_token_chunk(
    ctx: StreamContext,
    model: str,
    token_text: str,
    finish_reason: str | None = None,
    usage: UsageStats | None = None,
) -> bytes:
    """Serialize one OpenAI-compatible Server-Sent Event frame."""
    delta: dict[str, Any] = {} if finish_reason is not None else {"content": token_text}
    payload: dict[str, Any] = {
        "id": ctx.request_id,
        "object": "chat.completion.chunk",
        "created": ctx.created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage.to_dict()
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


SSE_DONE_FRAME: bytes = b"data: [DONE]\n\n"
