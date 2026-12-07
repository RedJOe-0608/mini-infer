# mini-infer

A minimal LLM inference engine built from scratch, inspired by vLLM.

## Features (planned)

- [ ] Paged attention (block-based KV cache)
- [ ] KV cache management (block allocator, eviction)
- [ ] Prefix caching
- [ ] Continuous batching scheduler
- [ ] Chunked prefill
- [ ] OpenAI-compatible HTTP server

## Setup

```bash
uv sync
uv run pytest
```
