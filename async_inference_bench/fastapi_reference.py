"""Production-style FastAPI + Pydantic v2 SSE streaming reference.

Compare this side-by-side with `mock_llm_server.py` (raw asyncio) once you
install `uv` and run `uv sync --extra serving`:
    uv run uvicorn async_inference_bench.fastapi_reference:app --port 8000

Key production patterns demonstrated:
  1. Pydantic v2 models (Rust-compiled validation, comparable to Jackson + Bean Validation).
  2. `StreamingResponse` yielding async SSE chunks without buffering the full response.
  3. Checking `await request.is_disconnected()` inside the decode loop so cancelled
     clients immediately free GPU slots instead of burning decode tokens.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Async Mock LLM Inference Server (FastAPI)")


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    model: str = "mock-llama-8b"
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=32, ge=1, le=4096)
    stream: bool = True


async def token_stream(req: ChatRequest, http_req: Request) -> AsyncIterator[bytes]:
    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    # Simulated GPU prefill
    await asyncio.sleep(0.025)

    for idx in range(req.max_tokens):
        # Critical AI Infra pattern: abort generation immediately when client disconnects!
        if await http_req.is_disconnected():
            return
        if idx > 0:
            await asyncio.sleep(0.012)
        chunk = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "delta": {"content": f" tok{idx}"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode()

    yield b"data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest, request: Request) -> StreamingResponse:
    return StreamingResponse(
        token_stream(body, request),
        media_type="text/event-stream",
    )
