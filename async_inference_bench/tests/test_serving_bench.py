"""Unit and integration tests for async SSE mock LLM server & load generator."""

from __future__ import annotations

import asyncio
import json
import unittest

from async_inference_bench.experiments import benchmark_mode
from async_inference_bench.load_generator import percentile, send_streaming_request
from async_inference_bench.mock_llm_server import MockLLMServer, ServerConfig
from async_inference_bench.protocol import (
    ChatCompletionRequest,
    StreamContext,
    UsageStats,
    format_sse_token_chunk,
)
from async_inference_bench.serving_primitives import AsyncMicroBatcher


class TestProtocol(unittest.TestCase):
    def test_request_parsing_and_validation(self) -> None:
        req = ChatCompletionRequest.from_dict(
            {
                "model": "qwen-7b",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 12,
                "stream": True,
            }
        )
        self.assertEqual(req.model, "qwen-7b")
        self.assertEqual(req.max_tokens, 12)
        self.assertIn("user: hello world", req.full_prompt_text())

        with self.assertRaises(ValueError):
            ChatCompletionRequest.from_dict({"messages": []})

        with self.assertRaises(ValueError):
            ChatCompletionRequest.from_dict(
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}
            )

    def test_sse_frame_format(self) -> None:
        ctx = StreamContext(request_id="chatcmpl-test", created=1700000000)
        frame = format_sse_token_chunk(
            ctx,
            model="mock-llama-8b",
            token_text=" hello",
            usage=UsageStats(prompt_tokens=10, completion_tokens=1),
        )
        self.assertTrue(frame.startswith(b"data: "))
        self.assertTrue(frame.endswith(b"\n\n"))
        parsed = json.loads(frame[6:].decode("utf-8"))
        self.assertEqual(parsed["choices"][0]["delta"]["content"], " hello")
        self.assertEqual(parsed["usage"]["total_tokens"], 11)

    def test_percentile_helper(self) -> None:
        vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        self.assertEqual(percentile(vals, 50), 50.0)
        self.assertEqual(percentile(vals, 90), 90.0)
        self.assertEqual(percentile(vals, 99), 100.0)
        self.assertEqual(percentile([], 99), 0.0)


class TestMockLLMServerIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_streaming_end_to_end(self) -> None:
        server = MockLLMServer(
            ServerConfig(
                mode="async_clean",
                prefill_delay_ms=10.0,
                itl_delay_ms=5.0,
            )
        )
        await server.start()
        try:
            res = await send_streaming_request(
                host="127.0.0.1",
                port=server.bound_port,
                prompt="Explain KV cache",
                max_tokens=8,
            )
            self.assertTrue(res.ok, msg=res.error)
            self.assertEqual(res.output_tokens, 8)
            self.assertEqual(len(res.itl_samples_ms), 7)
            self.assertGreaterEqual(res.ttft_ms, 8.0)
            self.assertGreater(res.e2e_ms, res.ttft_ms)
            self.assertEqual(server.metrics.requests_completed, 1)
            self.assertEqual(server.metrics.tokens_emitted, 8)
        finally:
            await server.stop()

    async def test_blocking_loop_degrades_ttft_vs_async_clean(self) -> None:
        """Prove programmatically that blocking the event loop blows up p99 TTFT."""
        clean = await benchmark_mode(
            mode="async_clean",
            concurrency=8,
            total_requests=16,
            output_tokens=6,
            cpu_work_units=60_000,
            prefill_delay_ms=10.0,
            itl_delay_ms=5.0,
        )
        blocked = await benchmark_mode(
            mode="blocking_loop",
            concurrency=8,
            total_requests=16,
            output_tokens=6,
            cpu_work_units=60_000,
            prefill_delay_ms=10.0,
            itl_delay_ms=5.0,
        )
        self.assertEqual(clean.succeeded, 16)
        self.assertEqual(blocked.succeeded, 16)
        self.assertGreater(blocked.ttft_p99_ms, clean.ttft_p99_ms * 1.5)


class TestAsyncMicroBatcher(unittest.IsolatedAsyncioTestCase):
    async def test_flushes_immediately_on_max_batch_size(self) -> None:
        observed_batches: list[list[int]] = []

        async def double_batch(items: list[int]) -> list[int]:
            observed_batches.append(list(items))
            return [x * 2 for x in items]

        # Long max_wait_ms ensures we only finish fast if max_batch_size triggers immediately.
        async with AsyncMicroBatcher(double_batch, max_batch_size=4, max_wait_ms=5_000.0) as batcher:
            results = await asyncio.wait_for(
                asyncio.gather(*(batcher.submit(i) for i in range(4))),
                timeout=0.5,
            )

        self.assertEqual(results, [0, 2, 4, 6])
        self.assertEqual(observed_batches, [[0, 1, 2, 3]])

    async def test_flushes_partial_batch_on_timeout(self) -> None:
        observed_batches: list[list[int]] = []

        async def double_batch(items: list[int]) -> list[int]:
            observed_batches.append(list(items))
            return [x * 2 for x in items]

        async with AsyncMicroBatcher(double_batch, max_batch_size=8, max_wait_ms=25.0) as batcher:
            results = await asyncio.gather(*(batcher.submit(x) for x in (10, 20, 30)))

        self.assertEqual(results, [20, 40, 60])
        self.assertEqual(observed_batches, [[10, 20, 30]])

    async def test_exception_isolation_keeps_worker_alive(self) -> None:
        call_count = 0

        async def flaky_batch(items: list[int]) -> list[int]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("transient GPU error")
            return [x + 1 for x in items]

        async with AsyncMicroBatcher(flaky_batch, max_batch_size=2, max_wait_ms=15.0) as batcher:
            bad_results = await asyncio.gather(
                batcher.submit(1),
                batcher.submit(2),
                return_exceptions=True,
            )
            for res in bad_results:
                self.assertIsInstance(res, ValueError)
                self.assertEqual(str(res), "transient GPU error")

            good_results = await asyncio.gather(batcher.submit(10), batcher.submit(20))
            self.assertEqual(good_results, [11, 21])

    async def test_mismatched_result_length_raises_runtime_error(self) -> None:
        async def broken_batch(items: list[int]) -> list[int]:
            return [items[0]]  # Buggy: returns fewer items than submitted

        async with AsyncMicroBatcher(broken_batch, max_batch_size=2, max_wait_ms=15.0) as batcher:
            results = await asyncio.gather(
                batcher.submit(1),
                batcher.submit(2),
                return_exceptions=True,
            )
            for res in results:
                self.assertIsInstance(res, RuntimeError)

    async def test_caller_cancellation_before_and_during_dispatch(self) -> None:
        batch_started = asyncio.Event()
        release_batch = asyncio.Event()
        seen_items: list[list[str]] = []

        async def gated_batch(items: list[str]) -> list[str]:
            seen_items.append(list(items))
            batch_started.set()
            await release_batch.wait()
            return [s.upper() for s in items]

        async with AsyncMicroBatcher(gated_batch, max_batch_size=2, max_wait_ms=25.0) as batcher:
            # 1) Cancel a caller BEFORE dispatch happens (during batching window).
            early_cancel = asyncio.create_task(batcher.submit("drop-me"))
            await asyncio.sleep(0)  # Let submit() enqueue item
            early_cancel.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await early_cancel

            # 2) Submit two callers, then cancel one WHILE batch_fn is actively running.
            inflight_cancel = asyncio.create_task(batcher.submit("cancel-mid-flight"))
            survivor = asyncio.create_task(batcher.submit("keep-me"))
            await asyncio.wait_for(batch_started.wait(), timeout=1.0)

            inflight_cancel.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await inflight_cancel

            release_batch.set()
            self.assertEqual(await survivor, "KEEP-ME")

            # Verify worker is still healthy after in-flight cancellation (no InvalidStateError).
            self.assertEqual(await batcher.submit("after"), "AFTER")

        self.assertEqual(seen_items[0], ["cancel-mid-flight", "keep-me"])
        self.assertEqual(seen_items[1], ["after"])

    async def test_graceful_close_flushes_pending_and_rejects_new(self) -> None:
        async def echo_batch(items: list[str]) -> list[str]:
            return [f"ok:{x}" for x in items]

        batcher = AsyncMicroBatcher(echo_batch, max_batch_size=8, max_wait_ms=5_000.0)
        await batcher.start()

        # Submit a partial batch, then close immediately; close() must flush without waiting 5s.
        t1 = asyncio.create_task(batcher.submit("a"))
        t2 = asyncio.create_task(batcher.submit("b"))
        await asyncio.sleep(0)

        await asyncio.wait_for(
            asyncio.gather(batcher.close(), batcher.close()),
            timeout=0.5,
        )
        self.assertEqual(await asyncio.gather(t1, t2), ["ok:a", "ok:b"])

        with self.assertRaises(RuntimeError):
            await batcher.submit("late")
        with self.assertRaises(RuntimeError):
            await batcher.start()

    async def test_lifecycle_validation_and_idempotent_start(self) -> None:
        async def noop_batch(items: list[int]) -> list[int]:
            return items

        with self.assertRaises(ValueError):
            AsyncMicroBatcher(noop_batch, max_batch_size=0)
        with self.assertRaises(ValueError):
            AsyncMicroBatcher(noop_batch, max_wait_ms=-1.0)

        # submit() before start() fails fast; close() before start() is safe.
        unstarted = AsyncMicroBatcher(noop_batch)
        with self.assertRaises(RuntimeError):
            await unstarted.submit(1)
        await unstarted.close()

        # Calling start() twice reuses the exact same background worker task.
        batcher = AsyncMicroBatcher(noop_batch, max_batch_size=2, max_wait_ms=10.0)
        await batcher.start()
        first_worker = batcher._worker_task
        await batcher.start()
        self.assertIs(batcher._worker_task, first_worker)
        await batcher.close()


if __name__ == "__main__":
    unittest.main()
