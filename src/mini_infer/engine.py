"""The engine loop: everything from concepts 1-11 put together.

    add_request(prompt)  ->  scheduler.waiting

    step():
        batch  = scheduler.schedule()          who runs, how many tokens each   (concepts 3-6)
        tokens = runner.execute(batch)         metadata, model, sampling        (concepts 7-11)
        for each request in batch:
            move its bookmark (num_computed_tokens)
            give keys to blocks that just became full (prefix caching)
            append its new token; finished? -> scheduler.finish (frees its blocks)

    generate(prompts) = add every prompt, then step() until all are finished
"""

import itertools
import json
from dataclasses import dataclass
from typing import Any

from mini_infer.config import EngineConfig
from mini_infer.detokenizer import IncrementalDetokenizer
from mini_infer.kv_cache import KVCacheManager
from mini_infer.loader import resolve_model_path
from mini_infer.model import Qwen3ForCausalLM
from mini_infer.model_runner import ModelRunner
from mini_infer.request import Request
from mini_infer.sampling import SamplingParams
from mini_infer.scheduler import Scheduler


@dataclass
class StepOutput:
    """What one request got from one step."""

    request_id: str
    token_id: int
    text: str                     # new text since the last StepOutput ("" without a tokenizer)
    finished: bool
    finish_reason: str | None     # "stop" or "length" once finished


@dataclass
class GenerationResult:
    request_id: str
    prompt_ids: list[int]
    output_ids: list[int]
    text: str
    finish_reason: str | None


class LLMEngine:
    def __init__(self, config: EngineConfig, model: Qwen3ForCausalLM | None = None,
                 tokenizer: Any = None, eos_token_ids: list[int] | None = None):
        """With only `config`, the model and tokenizer are loaded from config.model.
        Tests pass a small `model` (and no tokenizer) instead."""
        self.config = config
        if model is None:
            from transformers import AutoTokenizer

            path = resolve_model_path(config.model)
            tokenizer = tokenizer or AutoTokenizer.from_pretrained(path)
            if eos_token_ids is None:
                eos_token_ids = _read_eos_ids(path, tokenizer)
        self.tokenizer = tokenizer
        self.detokenizer = IncrementalDetokenizer(tokenizer) if tokenizer is not None else None
        self.eos_token_ids = set(eos_token_ids or [])

        self.runner = ModelRunner(config, model)
        self.kv = KVCacheManager(self.runner.num_blocks, config.block_size)
        self.scheduler = Scheduler(self.kv, config.max_num_seqs, config.max_num_batched_tokens)
        self.requests: dict[str, Request] = {}  # unfinished requests by id
        self._ids = itertools.count()
        self.last_batch_size = 0  # requests run by the last step()

    # ---------------------------------------------------------------- requests

    def add_request(self, prompt: str | list[int], params: SamplingParams | None = None,
                    request_id: str | None = None) -> str:
        params = params or SamplingParams()
        prompt_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not prompt_ids:
            raise ValueError("empty prompt")
        room = self.config.max_model_len - len(prompt_ids)
        if room < 1:
            raise ValueError(f"prompt is {len(prompt_ids)} tokens; max_model_len is {self.config.max_model_len}")
        # never generate past max_model_len: the cache and RoPE are sized for it
        params = SamplingParams(**{**params.__dict__, "max_tokens": min(params.max_tokens, room)})

        request_id = request_id or f"req-{next(self._ids)}"
        req = Request(request_id, prompt_ids, params)
        self.requests[request_id] = req
        self.scheduler.add(req)
        return request_id

    def abort(self, request_id: str) -> None:
        """Drop a request (e.g. the client disconnected) and free its blocks."""
        req = self.requests.pop(request_id, None)
        if req is not None:
            self.scheduler.finish(req)

    def has_unfinished(self) -> bool:
        return bool(self.requests)

    # ---------------------------------------------------------------- one step

    def step(self) -> list[StepOutput]:
        batch = self.scheduler.schedule()
        self.last_batch_size = len(batch)
        if not batch:
            return []
        tokens = self.runner.execute(batch)

        outputs = []
        for s, token in zip(batch, tokens):
            req = s.req
            req.num_computed_tokens += s.num_new_tokens
            self.kv.cache_full_blocks(req)
            if token is None:
                continue  # prefill chunk that has not reached the end of the prompt yet

            req.token_ids.append(token)
            req.finish_reason = self._finish_reason(req, token)
            finished = req.finish_reason is not None
            if finished:
                self.scheduler.finish(req)
                del self.requests[req.request_id]
            text = self.detokenizer.next_text(req.request_id, req.output_ids, finished) if self.detokenizer else ""
            outputs.append(StepOutput(req.request_id, token, text, finished, req.finish_reason))
        return outputs

    def _finish_reason(self, req: Request, token: int) -> str | None:
        params = req.sampling_params
        if not params.ignore_eos and token in self.eos_token_ids:
            return "stop"
        if token in params.stop_token_ids:
            return "stop"
        if len(req.output_ids) >= params.max_tokens:
            return "length"
        return None

    # ---------------------------------------------------------------- offline use

    def generate(self, prompts: list[str] | list[list[int]],
                 params: SamplingParams | list[SamplingParams] | None = None) -> list[GenerationResult]:
        """Run many prompts together (continuous batching) and return them in order."""
        params_list = params if isinstance(params, list) else [params] * len(prompts)
        ids = [self.add_request(p, sp) for p, sp in zip(prompts, params_list)]
        reqs = {rid: self.requests[rid] for rid in ids}
        idle = 0
        while self.has_unfinished():
            # an empty step can happen right after a preemption, but never twice in a row
            self.step()
            idle = idle + 1 if self.last_batch_size == 0 else 0
            if idle > 2:
                raise RuntimeError("requests are waiting but none fits in the KV cache")

        results = []
        for rid in ids:
            req = reqs[rid]
            text = self.tokenizer.decode(req.output_ids, skip_special_tokens=True) if self.tokenizer else ""
            results.append(GenerationResult(rid, req.token_ids[:req.prompt_len], req.output_ids, text,
                                            req.finish_reason))
        return results


def _read_eos_ids(path, tokenizer) -> list[int]:
    """generation_config.json lists every token that ends a reply (Qwen3: <|im_end|>, <|endoftext|>)."""
    ids = []
    gen = path / "generation_config.json"
    if gen.exists():
        eos = json.loads(gen.read_text(encoding="utf-8")).get("eos_token_id", [])
        ids = eos if isinstance(eos, list) else [eos]
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    return sorted(set(ids))
