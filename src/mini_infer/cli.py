"""Command line entry point.

    mini-infer generate "What is paged attention?" "Write a haiku about GPUs"
    mini-infer serve --port 8000        (OpenAI-compatible API at http://localhost:8000/v1)
"""

import argparse
import time

from mini_infer.config import EngineConfig
from mini_infer.sampling import SamplingParams


def add_engine_args(p: argparse.ArgumentParser) -> None:
    d = EngineConfig()
    p.add_argument("--model", default=d.model, help="Hugging Face repo id or local folder")
    p.add_argument("--max-model-len", type=int, default=d.max_model_len)
    p.add_argument("--max-num-seqs", type=int, default=d.max_num_seqs)
    p.add_argument("--max-num-batched-tokens", type=int, default=d.max_num_batched_tokens)
    p.add_argument("--gpu-memory-utilization", type=float, default=d.gpu_memory_utilization)
    p.add_argument("--enforce-eager", action="store_true", help="do not use CUDA graphs")


def engine_config(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(model=args.model, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                        max_num_batched_tokens=args.max_num_batched_tokens,
                        gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=args.enforce_eager)


def chat_prompt(tokenizer, text: str) -> str:
    """Wrap the text in the model's chat format, so it answers instead of continuing the text."""
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def cmd_generate(args: argparse.Namespace) -> None:
    from mini_infer.engine import LLMEngine

    engine = LLMEngine(engine_config(args))
    prompts = args.prompts if args.raw else [chat_prompt(engine.tokenizer, p) for p in args.prompts]
    params = SamplingParams(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                            max_tokens=args.max_tokens)

    start = time.perf_counter()
    results = engine.generate(prompts, params)
    seconds = time.perf_counter() - start

    for prompt, r in zip(args.prompts, results):
        print(f"\n### {prompt}\n{r.text.strip()}")
    num_tokens = sum(len(r.output_ids) for r in results)
    print(f"\n[{len(results)} prompts, {num_tokens} tokens in {seconds:.2f}s = {num_tokens / seconds:.1f} tokens/s]")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from mini_infer.async_engine import AsyncLLMEngine
    from mini_infer.engine import LLMEngine
    from mini_infer.server import create_app

    engine = AsyncLLMEngine(LLMEngine(engine_config(args)))
    uvicorn.run(create_app(engine, args.model), host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="mini-infer")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="answer one or more prompts")
    gen.add_argument("prompts", nargs="+")
    gen.add_argument("--max-tokens", type=int, default=256)
    gen.add_argument("--temperature", type=float, default=0.6)
    gen.add_argument("--top-k", type=int, default=20)
    gen.add_argument("--top-p", type=float, default=0.95)
    gen.add_argument("--raw", action="store_true", help="send the prompt as is, without the chat template")
    add_engine_args(gen)
    gen.set_defaults(func=cmd_generate)

    serve = sub.add_parser("serve", help="run the OpenAI-compatible HTTP server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    add_engine_args(serve)
    serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
