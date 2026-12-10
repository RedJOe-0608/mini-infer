# Roadmap

One concept at a time. Each concept is understood before moving on.
Variables are explained in [glossary.md](glossary.md).

Status: ✅ done · ⏭ next · ⬜ not started

## Part 1: Bookkeeping (pure Python, no GPU)

| # | Concept | File | Status |
|---|---|---|---|
| 1 | Request and the "bookmark" (`num_computed_tokens`) | `request.py` | ✅ |
| 2 | Paged blocks: `allocate` / `free` | `kv_cache.py` | ✅ |
| 3 | Scheduler: continuous batching, prefill vs decode, `finish` | `scheduler.py` | ✅ |
| 4 | Chunked prefill: splitting long prompts across steps | `scheduler.py` | ✅ |
| 5 | Preemption: what to do when blocks run out | `scheduler.py` | ✅ |
| 6 | Prefix caching: ref counts, block hashes, LRU eviction | `kv_cache.py`, `scheduler.py` | ✅ |

## Part 2: The model (torch + GPU)

| # | Concept | File | Status |
|---|---|---|---|
| 7 | Attention metadata: packing many requests into one batch | `attention.py` | ✅ |
| 8 | Paged attention: reading K/V through `block_ids` | `attention.py` | ✅ |
| 9 | The model: RMSNorm, RoPE, attention, MLP (Qwen3) | `model.py` | ✅ |
| 10 | Loading real weights, checked against Hugging Face | `loader.py` | ✅ |
| 11 | Sampling: greedy, temperature, top-k / top-p | `sampling.py` | ✅ |

## Part 3: Running it

| # | Concept | File | Status |
|---|---|---|---|
| 12 | Model runner and engine loop: **first real text generated** | `model_runner.py`, `engine.py` | ⏭ |
| 13 | CUDA graphs for faster decode | `model_runner.py` | ⬜ |
| 14 | Async engine and OpenAI-compatible server | `async_engine.py`, `server.py` | ⬜ |
| 15 | Benchmark against Hugging Face `generate` | `benchmarks/` | ⬜ |

## Notes

- Model: Qwen3-0.6B (fits a 4 GB GPU). Default attention backend: torch
  (flash-attn has no Windows wheels).
- Reference implementation: [tinyserve 1.0](https://github.com/priyammaz/tinyserve/tree/tinyserve-1.0),
  a single file (`serve.py`); mini-infer splits it into one file per concept.
