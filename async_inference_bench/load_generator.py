"""Async concurrent SSE load generator measuring real LLM serving SLOs.

Measures the exact metrics used in production inference benchmarks (`vllm bench serve`,
`sglang.bench_serving`, NVIDIA GenAI-Perf):
  - TTFT (Time to First Token): request send -> first content token received
  - ITL  (Inter-Token Latency): delta between consecutive content tokens
  - E2E  (End-to-End Latency):  request send -> [DONE] frame received
  - Output Tokens/sec & Request Throughput
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class RequestResult:
    ok: bool
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    itl_samples_ms: tuple[float, ...] = ()
    output_tokens: int = 0
    error: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    mode: str
    concurrency: int
    total_requests: int
    succeeded: int
    failed: int
    wall_time_s: float
    req_per_sec: float
    out_tok_per_sec: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    e2e_p99_ms: float


def percentile(values: list[float], p: float) -> float:
    """Compute nearest-rank percentile (0 <= p <= 100)."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = max(0, min(len(sorted_vals) - 1, math.ceil((p / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[idx]


async def send_streaming_request(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int = 16,
    model: str = "mock-llama-8b",
    timeout_s: float = 30.0,
) -> RequestResult:
    """Send one POST /v1/chat/completions SSE request over pure asyncio TCP."""
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")

    raw_request = (
        "POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("latin-1") + payload

    start_ns = time.perf_counter_ns()
    first_token_ns: int | None = None
    last_token_ns: int | None = None
    itl_samples: list[float] = []
    output_tokens = 0

    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout_s)
        writer.write(raw_request)
        await writer.drain()

        # Read HTTP status line & headers
        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if b"200" not in status_line:
            return RequestResult(ok=False, error=f"HTTP error: {status_line.decode('latin-1').strip()}")

        while True:
            header_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if header_line in (b"\r\n", b"\n", b""):
                break

        # Parse Server-Sent Events stream
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not line:
                break
            if not line.startswith(b"data: "):
                continue
            data_str = line[6:].strip().decode("utf-8")
            if data_str == "[DONE]":
                break

            frame = json.loads(data_str)
            delta = frame["choices"][0].get("delta", {})
            if "content" in delta and delta["content"]:
                now_ns = time.perf_counter_ns()
                if first_token_ns is None:
                    first_token_ns = now_ns
                else:
                    assert last_token_ns is not None
                    itl_samples.append((now_ns - last_token_ns) / 1_000_000.0)
                last_token_ns = now_ns
                output_tokens += 1

        end_ns = time.perf_counter_ns()
        if first_token_ns is None:
            return RequestResult(ok=False, error="Stream closed before receiving first token")

        return RequestResult(
            ok=True,
            ttft_ms=(first_token_ns - start_ns) / 1_000_000.0,
            e2e_ms=(end_ns - start_ns) / 1_000_000.0,
            itl_samples_ms=tuple(itl_samples),
            output_tokens=output_tokens,
        )
    except Exception as exc:
        return RequestResult(ok=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        if writer is not None:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


@dataclass(slots=True)
class LoadConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    mode_label: str = "unknown"
    concurrency: int = 24
    total_requests: int = 48
    output_tokens: int = 16
    prompt: str = field(
        default="Explain how PagedAttention eliminates KV-cache fragmentation in LLM serving engines."
    )


async def run_load_test(cfg: LoadConfig) -> BenchmarkSummary:
    """Fire `total_requests` bounded by `concurrency` using an asyncio.Semaphore."""
    semaphore = asyncio.Semaphore(cfg.concurrency)

    async def worker(req_idx: int) -> RequestResult:
        async with semaphore:
            return await send_streaming_request(
                host=cfg.host,
                port=cfg.port,
                prompt=f"[req-{req_idx}] {cfg.prompt}",
                max_tokens=cfg.output_tokens,
            )

    wall_start = time.perf_counter()
    results = await asyncio.gather(*(worker(i) for i in range(cfg.total_requests)))
    wall_time_s = max(1e-6, time.perf_counter() - wall_start)

    ok_results = [r for r in results if r.ok]
    ttfts = [r.ttft_ms for r in ok_results]
    e2es = [r.e2e_ms for r in ok_results]
    itls = [sample for r in ok_results for sample in r.itl_samples_ms]
    total_out_tokens = sum(r.output_tokens for r in ok_results)

    return BenchmarkSummary(
        mode=cfg.mode_label,
        concurrency=cfg.concurrency,
        total_requests=cfg.total_requests,
        succeeded=len(ok_results),
        failed=len(results) - len(ok_results),
        wall_time_s=wall_time_s,
        req_per_sec=len(ok_results) / wall_time_s,
        out_tok_per_sec=total_out_tokens / wall_time_s,
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p95_ms=percentile(ttfts, 95),
        ttft_p99_ms=percentile(ttfts, 99),
        itl_p50_ms=percentile(itls, 50),
        itl_p95_ms=percentile(itls, 95),
        itl_p99_ms=percentile(itls, 99),
        e2e_p99_ms=percentile(e2es, 99),
    )
