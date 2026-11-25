"""Pure asyncio HTTP/1.1 + SSE mock LLM inference server.

Supports four execution modes so you can empirically measure how Python's event
loop and GIL behave under concurrent streaming traffic:
  - async_clean:   Fast non-blocking token count (ideal baseline; simulates a
                   native Rust/C++ tokenizer that releases the GIL).
  - blocking_loop: Runs pure-Python CPU tokenization directly inside the asyncio
                   coroutine -> stalls ALL concurrent streams on the event loop.
  - thread_pool:   Offloads pure-Python CPU tokenization to ThreadPoolExecutor ->
                   avoids completely freezing I/O, but STILL suffers GIL contention!
  - process_pool:  Offloads pure-Python CPU tokenization to ProcessPoolExecutor ->
                   true multi-core parallelism with separate GILs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

from .protocol import (
    SSE_DONE_FRAME,
    ChatCompletionRequest,
    StreamContext,
    UsageStats,
    format_sse_token_chunk,
)
from .tokenizer_sim import cpu_heavy_tokenize

logger = logging.getLogger(__name__)

ExecutionMode = Literal["async_clean", "blocking_loop", "thread_pool", "process_pool"]


@dataclass(slots=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 0  # 0 asks OS for an ephemeral free port (great for tests/benchmarks)
    mode: ExecutionMode = "async_clean"
    prefill_delay_ms: float = 25.0
    itl_delay_ms: float = 12.0
    cpu_work_units: int = 80_000
    worker_count: int = field(default_factory=lambda: max(2, min(4, os.cpu_count() or 2)))


@dataclass(slots=True)
class ServerMetrics:
    requests_started: int = 0
    requests_completed: int = 0
    requests_disconnected: int = 0
    requests_errored: int = 0
    tokens_emitted: int = 0


class MockLLMServer:
    """Async HTTP/1.1 server streaming OpenAI-compatible SSE token chunks."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.metrics = ServerMetrics()
        self._server: asyncio.AbstractServer | None = None
        self._thread_pool: ThreadPoolExecutor | None = None
        self._process_pool: ProcessPoolExecutor | None = None

    @property
    def bound_port(self) -> int:
        if self._server is None or not self._server.sockets:
            raise RuntimeError("Server is not started")
        return int(self._server.sockets[0].getsockname()[1])

    async def start(self) -> None:
        if self.config.mode == "thread_pool":
            self._thread_pool = ThreadPoolExecutor(
                max_workers=self.config.worker_count,
                thread_name_prefix="tok-thread",
            )
        elif self.config.mode == "process_pool":
            self._process_pool = ProcessPoolExecutor(max_workers=self.config.worker_count)
            # Warm worker processes before timing starts so spawn cost doesn't skew TTFT.
            loop = asyncio.get_running_loop()
            warm_tasks = [
                loop.run_in_executor(self._process_pool, cpu_heavy_tokenize, "warmup", 10)
                for _ in range(self.config.worker_count)
            ]
            await asyncio.gather(*warm_tasks)

        self._server = await asyncio.start_server(
            self._handle_connection,
            host=self.config.host,
            port=self.config.port,
            backlog=512,
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._thread_pool is not None:
            self._thread_pool.shutdown(wait=True)
            self._thread_pool = None
        if self._process_pool is not None:
            self._process_pool.shutdown(wait=True)
            self._process_pool = None

    async def _tokenize_prompt(self, prompt_text: str) -> list[int]:
        mode = self.config.mode
        if mode == "async_clean":
            words = prompt_text.split()
            return list(range(max(4, len(words) * 2)))
        if mode == "blocking_loop":
            # ANTI-PATTERN: Pure-Python CPU work directly on the asyncio event loop!
            return cpu_heavy_tokenize(prompt_text, self.config.cpu_work_units)
        if mode == "thread_pool":
            assert self._thread_pool is not None
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._thread_pool,
                cpu_heavy_tokenize,
                prompt_text,
                self.config.cpu_work_units,
            )
        if mode == "process_pool":
            assert self._process_pool is not None
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._process_pool,
                cpu_heavy_tokenize,
                prompt_text,
                self.config.cpu_work_units,
            )
        raise ValueError(f"Unsupported mode: {mode}")

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=10.0)
            if not request_line:
                return

            parts = request_line.decode("latin-1").strip().split()
            if len(parts) < 2:
                await self._send_json(writer, 400, {"error": "malformed request line"})
                return
            method, path = parts[0], parts[1]

            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=10.0)
                if line in (b"\r\n", b"\n", b""):
                    break
                if b":" in line:
                    k, v = line.decode("latin-1").split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_length = int(headers.get("content-length", "0"))
            body = await asyncio.wait_for(reader.readexactly(content_length), timeout=10.0) if content_length > 0 else b""

            if method == "GET" and path == "/health":
                await self._send_json(writer, 200, {"status": "ok", "mode": self.config.mode})
                return

            if method == "GET" and path == "/metrics":
                await self._send_json(
                    writer,
                    200,
                    {
                        "mode": self.config.mode,
                        "requests_started": self.metrics.requests_started,
                        "requests_completed": self.metrics.requests_completed,
                        "requests_disconnected": self.metrics.requests_disconnected,
                        "requests_errored": self.metrics.requests_errored,
                        "tokens_emitted": self.metrics.tokens_emitted,
                    },
                )
                return

            if method != "POST" or path != "/v1/chat/completions":
                await self._send_json(writer, 404, {"error": f"not found: {method} {path}"})
                return

            try:
                req = ChatCompletionRequest.from_dict(json.loads(body.decode("utf-8")))
            except (json.JSONDecodeError, ValueError, KeyError) as exc:
                self.metrics.requests_errored += 1
                await self._send_json(writer, 400, {"error": str(exc)})
                return

            await self._serve_chat_completion(req, writer)
        except (ConnectionResetError, BrokenPipeError):
            self.metrics.requests_disconnected += 1
        except asyncio.CancelledError:
            self.metrics.requests_disconnected += 1
            raise
        except Exception:
            self.metrics.requests_errored += 1
            logger.exception("Unhandled error while serving request")
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _serve_chat_completion(
        self,
        req: ChatCompletionRequest,
        writer: asyncio.StreamWriter,
    ) -> None:
        self.metrics.requests_started += 1
        ctx = StreamContext()

        # 1. Prompt tokenization (CPU work — this is where mode differences show up!)
        prompt_tokens = await self._tokenize_prompt(req.full_prompt_text())

        # 2. Simulated GPU Prefill phase (compute-bound, releases event loop while waiting on GPU)
        await asyncio.sleep(self.config.prefill_delay_ms / 1000.0)

        if not req.stream:
            # Non-streaming response: waits for full decode before returning anything.
            await asyncio.sleep((self.config.itl_delay_ms * req.max_tokens) / 1000.0)
            self.metrics.tokens_emitted += req.max_tokens
            self.metrics.requests_completed += 1
            text = " ".join(f"tok{i}" for i in range(req.max_tokens))
            await self._send_json(
                writer,
                200,
                {
                    "id": ctx.request_id,
                    "object": "chat.completion",
                    "created": ctx.created,
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": UsageStats(len(prompt_tokens), req.max_tokens).to_dict(),
                },
            )
            return

        # 3. Streaming SSE response headers (chunked transfer encoding not needed when
        #    Connection: close is set, keeping our pure-stdlib HTTP parser crystal clear).
        response_headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("latin-1")
        writer.write(response_headers)
        await writer.drain()

        # 4. Simulated GPU Decode loop (memory-bandwidth-bound autoregressive token emission)
        for token_idx in range(req.max_tokens):
            if token_idx > 0:
                await asyncio.sleep(self.config.itl_delay_ms / 1000.0)
            chunk = format_sse_token_chunk(ctx, req.model, f" tok{token_idx}")
            writer.write(chunk)
            # Backpressure check: pauses coroutine if client's TCP recv buffer fills up!
            await writer.drain()
            self.metrics.tokens_emitted += 1

        # 5. Final usage frame + [DONE] sentinel
        usage = UsageStats(prompt_tokens=len(prompt_tokens), completion_tokens=req.max_tokens)
        writer.write(format_sse_token_chunk(ctx, req.model, "", finish_reason="length", usage=usage))
        writer.write(SSE_DONE_FRAME)
        await writer.drain()
        self.metrics.requests_completed += 1

    @staticmethod
    async def _send_json(writer: asyncio.StreamWriter, status: int, payload: dict[str, object]) -> None:
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 429: "Too Many Requests"}.get(status, "Error")
        body = json.dumps(payload).encode("utf-8")
        headers = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("latin-1")
        writer.write(headers + body)
        await writer.drain()
