# mini-infer

A minimal LLM inference engine built from scratch, inspired by vLLM. It serves
Qwen3-0.6B on a 4 GB laptop GPU (RTX 3050).

## Features

- [x] Paged attention (block-based KV cache)
- [x] KV cache management (block allocator, ref counts, LRU eviction)
- [x] Prefix caching (hash-chained full blocks)
- [x] Continuous batching scheduler with preemption
- [x] Chunked prefill
- [x] Qwen3 model in plain PyTorch, logits checked against Hugging Face
- [x] Batched sampling: greedy, temperature, top-k, top-p
- [x] CUDA graphs for decode
- [x] OpenAI-compatible HTTP server with streaming
- [ ] Benchmark against Hugging Face `generate`

## Setup

```bash
uv sync
uv run pytest
```

## Usage

```bash
# answer prompts (downloads Qwen/Qwen3-0.6B on first use)
uv run mini-infer generate "What is the capital of France?" "Write a haiku about GPUs."

# OpenAI-compatible server at http://localhost:8000/v1
uv run mini-infer serve --port 8000
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

## Layout

| File | What it does |
|---|---|
| `request.py` | one request: its tokens and how many are already in the cache |
| `kv_cache.py` | which KV blocks are free and who owns them; prefix caching |
| `scheduler.py` | who runs each step: continuous batching, chunked prefill, preemption |
| `attention.py` | batch metadata and paged attention (prefill and decode paths) |
| `model.py` | Qwen3: RMSNorm, RoPE, attention, SwiGLU MLP |
| `loader.py` | loads Hugging Face safetensors weights |
| `sampling.py` | temperature / top-k / top-p sampling |
| `model_runner.py` | GPU memory, KV cache tensors, CUDA graphs, one step |
| `engine.py` | the step loop and `generate` |
| `async_engine.py`, `server.py` | background engine thread and the HTTP API |
| `cli.py` | `mini-infer generate` / `mini-infer serve` |

See [docs/roadmap.md](docs/roadmap.md) for the build order and
[docs/glossary.md](docs/glossary.md) for every variable.
