"""CPU-bound tokenizer / preprocessing workload that holds the Python GIL.

Why this exists (Java -> Python mental model):
In Java, offloading CPU work to a ThreadPoolExecutor runs in true parallel across
OS threads on multiple CPU cores. In CPython, pure-Python bytecode holds the
Global Interpreter Lock (GIL): only ONE thread executes Python bytecode at a time.

Real production AI serving hits this exact trap when engineers write pure-Python
prompt templating, JSON parsing, guardrails, regex PII scrubbing, or naive BPE
loops inside an async FastAPI/vLLM API server:
  1) Running it directly in `async def` freezes the entire asyncio event loop.
  2) Offloading it to `ThreadPoolExecutor` STILL starves the event loop via GIL
     contention and fails to scale across CPU cores!
  3) Moving it to `ProcessPoolExecutor` (separate GILs) or a native C++/Rust
     extension that releases the GIL (e.g., Hugging Face `tokenizers`) restores
     low p99 TTFT and smooth Inter-Token Latency (ITL).
"""

from __future__ import annotations

import hashlib


def cpu_heavy_tokenize(text: str, work_units: int = 12_000) -> list[int]:
    """Simulate a pure-Python CPU-bound preprocessing/BPE pass holding the GIL.

    Note: We intentionally execute a pure-Python loop (not just a single C call
    like `hashlib.pbkdf2_hmac`, which releases the GIL!) so you can directly
    observe the difference between ThreadPoolExecutor and ProcessPoolExecutor.
    """
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).digest()
    acc = int.from_bytes(digest[:4], "big")

    # Pure-Python arithmetic loop: holds the GIL for every bytecode instruction.
    for i in range(work_units):
        acc = (acc * 1103515245 + 12345 + i) & 0x7FFFFFFF

    # Derive deterministic pseudo-token IDs proportional to prompt words.
    words = text.split()
    token_count = max(4, len(words) * 2)
    return [((acc + idx * 31) % 50257) for idx in range(token_count)]
