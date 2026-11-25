# AI Infrastructure Labs

Production-oriented systems experiments, benchmarks, and serving primitives for **LLM Inference & ML Platform Infrastructure**.

## Modules
- [`async_inference_bench/`](async_inference_bench/) — Pure `asyncio` OpenAI-compatible SSE streaming server, concurrent TTFT/ITL load generator, GIL vs. `ThreadPoolExecutor` vs. `ProcessPoolExecutor` concurrency benchmark, and FastAPI/Pydantic reference.

## Quickstart (Zero-Dependency Python 3.12+)

All core modules, tests, and benchmarks run directly on standard Python 3.12+ with zero third-party installs required:

```bash
# Run unit & integration tests
make test

# Run the 4-mode concurrency & GIL benchmark (async_clean vs blocking_loop vs thread_pool vs process_pool)
make experiment
```

## Optional: Setting Up `uv` (Modern Python Toolchain)

To run the FastAPI/Pydantic v2 reference server (`async_inference_bench/fastapi_reference.py`) and linters (`ruff`, `mypy`, `pytest`):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra serving --extra dev

# Run FastAPI reference server
uv run uvicorn async_inference_bench.fastapi_reference:app --port 8000

# Lint and type-check
uv run ruff check .
uv run mypy async_inference_bench
```
