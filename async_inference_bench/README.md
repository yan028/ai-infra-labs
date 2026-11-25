# Async SSE Inference Bench (`async_inference_bench`)

A zero-dependency Python 3.12+ benchmark harness and reference implementation exploring **async streaming LLM serving, CPython GIL contention, and tail-latency SLOs (`TTFT` & `ITL`)**.

---

## 1. Architecture & Components

- [`protocol.py`](protocol.py) — OpenAI-compatible `/v1/chat/completions` request parsing & Server-Sent Events (`data: {...}\n\n`, `data: [DONE]\n\n`) framing.
- [`tokenizer_sim.py`](tokenizer_sim.py) — Pure-Python CPU-bound preprocessing/BPE workload designed to hold the CPython GIL.
- [`mock_llm_server.py`](mock_llm_server.py) — Pure `asyncio` HTTP/1.1 SSE streaming server supporting 4 execution modes (`async_clean`, `blocking_loop`, `thread_pool`, `process_pool`).
- [`load_generator.py`](load_generator.py) — Concurrent async SSE benchmark client computing **TTFT**, **ITL**, **E2E**, **RPS**, and **Output Tokens/sec**.
- [`experiments.py`](experiments.py) — Side-by-side 4-mode benchmark CLI.
- [`fastapi_reference.py`](fastapi_reference.py) — Production FastAPI + Pydantic v2 equivalent with disconnect detection (`await request.is_disconnected()`).
- [`serving_primitives.py`](serving_primitives.py) — Core serving primitives to implement & test: `AsyncMicroBatcher`, max-in-flight 429 load shedding, and real-time prefill disconnect cancellation.

---

## 2. Java / JVM → Systems Python Mental Model

| Java / JVM Concept | Python (3.12+) Equivalent | Production AI Infra Gotcha |
| :--- | :--- | :--- |
| Maven / Gradle + JDK | **`uv`** + `pyproject.toml` | Pin deps & Python version with `uv`; avoid global `pip install`. |
| Checkstyle + SpotBugs + javac | **`ruff`** + **`mypy --strict`** | Enforce static type checks in CI. |
| Jackson + Bean Validation | **Pydantic v2** (Rust core) / `@dataclass(slots=True)` | Use `slots=True` on hot-path dataclasses to avoid per-object `__dict__` heap overhead. |
| Netty / Project Reactor | **`asyncio`** (single-threaded event loop) | Calling ANY blocking I/O or pure-Python CPU loop inside `async def` stalls *all* concurrent streams. |
| `ExecutorService` / `ForkJoinPool` | **`ThreadPoolExecutor`** *(I/O or GIL-releasing native libs only)* | Pure-Python CPU work in threads still contends on the **GIL**—degrading p99 ITL worse than single-threaded execution. |
| Separate JVM workers | **`ProcessPoolExecutor`** / `multiprocessing` | True multi-core CPU parallelism in CPython (separate GIL per process), with IPC serialization overhead. |
| Native JNI / off-heap | **PyTorch / NumPy / HF `tokenizers` (C++/Rust)** | Native extensions drop the GIL during tensor/BPE execution. |
| Netty `Channel.isWritable()` | `await writer.drain()` | Cooperative TCP backpressure preventing slow SSE clients from bloating memory. |

---

## 3. Running Tests & Benchmarks

```bash
# From repo root (ai-infra-labs/)
make test
make experiment
```

### Benchmark Results (24 concurrent streams, 48 requests, 16 output tokens, `cpu_work_units=150000`)

| Mode | RPS | Output Tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | E2E p99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `async_clean` *(baseline / native Rust tokenizer)* | 116.2 | 1859.3 | 26.0ms | 31.4ms | 11.3ms | 17.2ms | 205.5ms |
| `blocking_loop` *(CPU loop inside `async def`)* | 41.5 | 663.3 | 369.6ms | 423.9ms | 11.2ms | 19.1ms | 839.9ms |
| `thread_pool` *(`ThreadPoolExecutor` + GIL contention)* | **33.1** | **529.3** | 279.0ms | **534.7ms** | 11.6ms | **215.1ms** | **1010.7ms** |
| `process_pool` *(`ProcessPoolExecutor`, separate GILs)* | **92.9** | **1486.7** | **58.0ms** | **134.2ms** | **10.7ms** | **14.1ms** | **296.8ms** |

### Key Takeaway: Why `thread_pool` Degrades ITL p99 by 12.5×
- In `blocking_loop`, CPU tokenization stalls the event loop sequentially, inflating **TTFT p99** (31ms → 424ms).
- In `thread_pool`, worker threads running pure-Python bytecode thrash CPython's **GIL** against each other *and* against the `asyncio` event-loop thread trying to flush SSE tokens every 10ms—driving **ITL p99 to 215.1ms** and dropping throughput below single-threaded execution (`33.1` vs `41.5` RPS).
- In `process_pool`, each worker runs with an isolated GIL: **ITL p99 drops straight back to 14.1ms** and throughput jumps **2.8×** over threads.
- **Takeaway for Production Serving:** Keep Python API frontends strictly async I/O; push CPU-heavy work (tokenization, guardrails, JSON validation, image decoding) to GIL-releasing native extensions (`tokenizers`, `pydantic` v2, `orjson`, `xgrammar`), worker processes, or Go/Rust gateway sidecars.

---

## 4. Serving Primitives Roadmap (In Progress)

See [`serving_primitives.py`](serving_primitives.py) and add unit tests in [`tests/test_serving_bench.py`](tests/test_serving_bench.py):
- [ ] **`AsyncMicroBatcher`**: Dynamic batching window flushing on `max_batch_size` OR `max_wait_ms` with per-caller `Future` resolution and exception propagation.
- [ ] **Admission Control & 429 Load Shedding**: Bound `max_in_flight` streams in `MockLLMServer` with guaranteed slot release on disconnect/error.
- [ ] **Real-Time Disconnect Cancellation**: Concurrent EOF watcher cancelling in-flight prefill/decode immediately when a client drops the socket.
