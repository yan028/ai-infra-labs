"""Core async LLM serving primitives (micro-batching, admission control, disconnect cancellation).

Implement these three production serving primitives and verify them in
`tests/test_serving_bench.py`:
  1. `AsyncMicroBatcher` — dynamic size/timeout batching for GPU inference endpoints.
  2. Max-in-flight admission control + HTTP 429 load shedding in `MockLLMServer`.
  3. Real-time client disconnect cancellation during prefill in `MockLLMServer`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, Self, TypeVar

T = TypeVar("T")
R = TypeVar("R")


# ---------------------------------------------------------------------------
# Challenge 1: Async Dynamic Micro-Batcher (Classic ML Serving Interview Prompt)
# ---------------------------------------------------------------------------
# In GPU model serving (Triton / Ray Serve / embedding services), individual
# HTTP requests arrive asynchronously, but GPUs need batches to saturate
# Tensor Cores.
#
# Implement `AsyncMicroBatcher`:
# - Callers invoke `await batcher.submit(item)` concurrently.
# - Collect incoming items until EITHER:
#     (a) `len(batch) == max_batch_size`, OR
#     (b) `max_wait_ms` has elapsed since the FIRST item in the current batch arrived.
# - Call `await batch_fn(items)` once with the list of items, and resolve each
#   caller's Future with its corresponding result (or propagate exceptions!).
# - Must be safe under high concurrency and cleanly flush on `close()`.


@dataclass(slots=True)
class _PendingItem(Generic[T, R]):
    item: T
    future: asyncio.Future[R]


class AsyncMicroBatcher(Generic[T, R]):
    def __init__(
        self,
        batch_fn: Callable[[list[T]], Awaitable[list[R]]],
        max_batch_size: int = 8,
        max_wait_ms: float = 15.0,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be non-negative")

        self._batch_fn = batch_fn
        self._max_batch_size = max_batch_size
        self._max_wait_s = max_wait_ms / 1000.0
        self._queue: asyncio.Queue[_PendingItem[T, R] | None] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._closed: bool = False

    async def start(self) -> None:
        """Start the background batch-dispatch loop (idempotent)."""
        if self._closed:
            raise RuntimeError("Cannot start a closed AsyncMicroBatcher")
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._worker_task = asyncio.create_task(
            self._run_loop(),
            name="async-micro-batcher-worker",
        )

    async def _run_loop(self) -> None:
        """Background loop that forms batches and dispatches them to _batch_fn."""
        loop = asyncio.get_running_loop()

        while True:
            first = await self._queue.get()
            if first is None:
                # Idle shutdown: close() signaled no more items will arrive.
                break
            if first.future.done():
                # Caller already cancelled/timed out while sitting in queue.
                continue

            batch: list[_PendingItem[T, R]] = [first]
            shutting_down = False
            deadline = loop.time() + self._max_wait_s

            # Single monotonic timer for the whole batch window (Python 3.11+).
            try:
                async with asyncio.timeout_at(deadline):
                    while len(batch) < self._max_batch_size:
                        try:
                            # Fast-path drain without scheduling an await/timer tick.
                            next_item = self._queue.get_nowait()
                        except asyncio.QueueEmpty:
                            next_item = await self._queue.get()

                        if next_item is None:
                            shutting_down = True
                            break
                        if not next_item.future.done():
                            batch.append(next_item)
            except TimeoutError:
                pass

            await self._dispatch_batch(batch)
            if shutting_down:
                break

    async def _dispatch_batch(self, batch: list[_PendingItem[T, R]]) -> None:
        """Execute _batch_fn for active items and resolve each caller's Future."""
        active = [pending for pending in batch if not pending.future.done()]
        if not active:
            return

        try:
            results = await self._batch_fn([pending.item for pending in active])
            if len(results) != len(active):
                raise RuntimeError(
                    f"batch_fn returned {len(results)} results for {len(active)} items"
                )
        except Exception as exc:
            for pending in active:
                if not pending.future.done():
                    pending.future.set_exception(exc)
            return

        for pending, result in zip(active, results, strict=True):
            if not pending.future.done():
                pending.future.set_result(result)

    async def submit(self, item: T) -> R:
        """Enqueue one item and await its individual batched result."""
        if self._closed:
            raise RuntimeError("Cannot submit to a closed AsyncMicroBatcher")
        if self._worker_task is None or self._worker_task.done():
            raise RuntimeError("AsyncMicroBatcher is not running; call await start() first")

        future: asyncio.Future[R] = asyncio.get_running_loop().create_future()
        # No `await` between the _closed check and put_nowait(): guaranteed atomic
        # in single-threaded asyncio, so an item can never land after close()'s None sentinel.
        self._queue.put_nowait(_PendingItem(item=item, future=future))
        return await future

    async def close(self) -> None:
        """Stop accepting new items, flush queued batches, and wait for worker exit (idempotent)."""
        already_closed = self._closed
        self._closed = True

        worker = self._worker_task
        if worker is None:
            return

        if not already_closed and not worker.done():
            # Zero `await` between `_closed = True` and `put_nowait(None)`:
            # guarantees no submit() can enqueue an item after the shutdown sentinel.
            self._queue.put_nowait(None)

        try:
            await worker
        finally:
            if self._worker_task is worker:
                self._worker_task = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        await self.close()


# ---------------------------------------------------------------------------
# Challenge 2: Max-In-Flight Admission Control + 429 Load Shedding
# ---------------------------------------------------------------------------
# Extend `MockLLMServer` (in `mock_llm_server.py`) with:
# - `max_in_flight: int` config parameter.
# - Track active streaming requests; if a new request arrives when
#   `active >= max_in_flight`, immediately return HTTP 429 with a
#   `Retry-After: 1` header instead of letting unbounded queues blow up TTFT!
# - Ensure the slot is ALWAYS released in a `finally:` block, even on client
#   disconnect or exception.


# ---------------------------------------------------------------------------
# Challenge 3: Real-Time Client Disconnect Cancellation Detection
# ---------------------------------------------------------------------------
# Notice a subtle bug in `MockLLMServer._serve_chat_completion`:
# If a client closes the TCP socket while the server is sleeping inside
# `prefill_delay_ms`, the server won't notice until it tries to `write()`.
# Add a concurrent disconnect-watcher task (reading EOF from `reader`) that
# cancels the generation task immediately on client disconnect and increments
# `metrics.requests_disconnected` without emitting extra wasted tokens!
