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


if __name__ == "__main__":
    unittest.main()
