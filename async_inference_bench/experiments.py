"""CLI benchmark comparing 4 Python concurrency modes for SSE LLM serving.

Run with:
    python3 -m async_inference_bench.experiments
"""

from __future__ import annotations

import argparse
import asyncio
from typing import cast

from .load_generator import BenchmarkSummary, LoadConfig, run_load_test
from .mock_llm_server import ExecutionMode, MockLLMServer, ServerConfig

ALL_MODES: tuple[ExecutionMode, ...] = (
    "async_clean",
    "blocking_loop",
    "thread_pool",
    "process_pool",
)


async def benchmark_mode(
    mode: ExecutionMode,
    concurrency: int,
    total_requests: int,
    output_tokens: int,
    cpu_work_units: int,
    prefill_delay_ms: float,
    itl_delay_ms: float,
) -> BenchmarkSummary:
    server = MockLLMServer(
        ServerConfig(
            mode=mode,
            cpu_work_units=cpu_work_units,
            prefill_delay_ms=prefill_delay_ms,
            itl_delay_ms=itl_delay_ms,
        )
    )
    await server.start()
    try:
        return await run_load_test(
            LoadConfig(
                host="127.0.0.1",
                port=server.bound_port,
                mode_label=mode,
                concurrency=concurrency,
                total_requests=total_requests,
                output_tokens=output_tokens,
            )
        )
    finally:
        await server.stop()


def print_summary_table(summaries: list[BenchmarkSummary]) -> None:
    header = (
        f"{'MODE':<15} | {'OK/TOT':>7} | {'RPS':>6} | {'TOK/S':>7} | "
        f"{'TTFT p50':>9} | {'TTFT p99':>9} | {'ITL p50':>8} | {'ITL p99':>8} | {'E2E p99':>9}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for s in summaries:
        print(
            f"{s.mode:<15} | {s.succeeded:>3}/{s.total_requests:<3} | {s.req_per_sec:>6.1f} | "
            f"{s.out_tok_per_sec:>7.1f} | {s.ttft_p50_ms:>7.1f}ms | {s.ttft_p99_ms:>7.1f}ms | "
            f"{s.itl_p50_ms:>6.1f}ms | {s.itl_p99_ms:>6.1f}ms | {s.e2e_p99_ms:>7.1f}ms"
        )
    print(sep)


async def main_async(args: argparse.Namespace) -> None:
    modes = cast(list[ExecutionMode], args.modes)
    print(
        f"Running Async SSE Concurrency & GIL Benchmark | concurrency={args.concurrency}, "
        f"requests={args.requests}, output_tokens={args.output_tokens}, "
        f"cpu_work_units={args.cpu_work_units}"
    )
    summaries: list[BenchmarkSummary] = []
    for mode in modes:
        print(f"  -> Benchmarking mode='{mode}' ...", flush=True)
        summary = await benchmark_mode(
            mode=mode,
            concurrency=args.concurrency,
            total_requests=args.requests,
            output_tokens=args.output_tokens,
            cpu_work_units=args.cpu_work_units,
            prefill_delay_ms=args.prefill_ms,
            itl_delay_ms=args.itl_ms,
        )
        summaries.append(summary)
    print_summary_table(summaries)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async SSE + GIL serving concurrency benchmark")
    parser.add_argument("--modes", nargs="+", choices=ALL_MODES, default=list(ALL_MODES))
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--cpu-work-units", type=int, default=120_000)
    parser.add_argument("--prefill-ms", type=float, default=20.0)
    parser.add_argument("--itl-ms", type=float, default=10.0)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
