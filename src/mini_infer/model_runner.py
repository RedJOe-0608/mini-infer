"""Runs one scheduled batch on the GPU and returns the sampled tokens.

    list[ScheduledRequest] -> metadata -> model forward (with the KV cache)
                           -> logits of each request's last new token -> sample

It also owns the GPU memory: the model weights and the KV cache tensors.
The scheduler / KVCacheManager only hand out block *numbers*; this is where
those numbers point.
"""

import math

import torch

from mini_infer.attention import (
    AttentionMetadata,
    DecodeAttention,
    KVCaches,
    PrefillAttention,
    attend,
    build_attention_metadata,
)
from mini_infer.config import EngineConfig
from mini_infer.loader import load_model
from mini_infer.model import Qwen3ForCausalLM
from mini_infer.sampling import SamplingParams, sample
from mini_infer.scheduler import ScheduledRequest


class ModelRunner:
    def __init__(self, config: EngineConfig, model: Qwen3ForCausalLM | None = None):
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = getattr(torch, config.dtype)
        self.block_size = config.block_size
        self.model = model if model is not None else load_model(
            config.model, self.dtype, self.device, max_positions=config.max_model_len)
        self.model_config = self.model.config

        # the most blocks one request can own: a full max_model_len sequence
        self.max_blocks_per_seq = math.ceil(config.max_model_len / self.block_size)
        self.num_blocks = config.num_gpu_blocks or self._count_kv_blocks()
        self.kv_caches = self._allocate_kv_cache(self.num_blocks)

    # ---------------------------------------------------------------- memory

    def bytes_per_block(self) -> int:
        c = self.model_config
        # K and V, in every layer, for block_size tokens
        per_token = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * self.dtype.itemsize
        return per_token * self.block_size

    @torch.inference_mode()
    def _count_kv_blocks(self) -> int:
        """Give the KV cache whatever GPU memory is left after the weights and the
        biggest forward pass (a full max_num_batched_tokens prefill)."""
        if self.device.type != "cuda":
            raise ValueError("set EngineConfig.num_gpu_blocks when not running on a GPU")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # A dummy prefill with plain causal attention (no cache yet) to measure
        # the peak memory of the activations on top of the weights.
        n = min(self.config.max_num_batched_tokens, self.config.max_model_len)
        ids = torch.zeros(n, dtype=torch.long, device=self.device)
        pos = torch.arange(n, device=self.device)
        hidden = self.model(ids, pos, lambda layer, q, k, v: attend(q, k, v))
        self.model.compute_logits(hidden[-self.config.max_num_seqs:])
        torch.cuda.synchronize()

        peak = torch.cuda.max_memory_allocated()
        total = torch.cuda.get_device_properties(self.device).total_memory
        budget = total * self.config.gpu_memory_utilization - peak
        num_blocks = int(budget // self.bytes_per_block())
        if num_blocks < self.max_blocks_per_seq:
            raise RuntimeError(f"only {num_blocks} KV blocks fit; lower max_model_len or max_num_batched_tokens")
        return num_blocks

    def _allocate_kv_cache(self, num_blocks: int) -> KVCaches:
        c = self.model_config
        # one tensor for everything: [layers, K/V, num_blocks, block_size, kv_heads, head_dim]
        cache = torch.zeros(c.num_hidden_layers, 2, num_blocks, self.block_size, c.num_key_value_heads,
                            c.head_dim, dtype=self.dtype, device=self.device)
        return [(cache[i, 0], cache[i, 1]) for i in range(c.num_hidden_layers)]

    # ---------------------------------------------------------------- one step

    @torch.inference_mode()
    def execute(self, batch: list[ScheduledRequest]) -> list[int | None]:
        """Run one step. Returns, per scheduled request, its new token, or None
        for a prefill chunk that does not reach the end of the prompt yet."""
        meta = build_attention_metadata(batch, self.block_size)

        if all(s.num_new_tokens == 1 for s in batch):
            hidden = self._forward_decode(meta)
        else:
            hidden = self._forward_prefill(meta)

        # Only the last new token of a request predicts its next token. A chunk
        # that stops mid-prompt predicts a token we already know, so it is skipped.
        producing = [i for i, s in enumerate(batch) if s.produces_token]
        if not producing:
            return [None] * len(batch)
        last = torch.tensor([meta.cu_seqlens_q[i + 1] - 1 for i in producing], device=self.device)
        logits = self.model.compute_logits(hidden[last])

        params: list[SamplingParams] = [batch[i].req.sampling_params or SamplingParams() for i in producing]
        tokens = sample(
            logits,
            torch.tensor([p.temperature for p in params], device=self.device),
            torch.tensor([p.top_k for p in params], device=self.device),
            torch.tensor([p.top_p for p in params], device=self.device),
        ).tolist()

        out: list[int | None] = [None] * len(batch)
        for i, token in zip(producing, tokens):
            out[i] = token
        return out

    def _forward_prefill(self, meta: AttentionMetadata) -> torch.Tensor:
        ids = torch.tensor(meta.input_ids, device=self.device)
        pos = torch.tensor(meta.positions, device=self.device)
        return self.model(ids, pos, PrefillAttention(self.kv_caches, meta, self.device))

    def _forward_decode(self, meta: AttentionMetadata) -> torch.Tensor:
        # pad block tables to the same length with block 0 (masked out by seq_lens)
        width = max(len(t) for t in meta.block_tables)
        tables = [t + [0] * (width - len(t)) for t in meta.block_tables]
        attn = DecodeAttention(
            self.kv_caches,
            torch.tensor(meta.slot_mapping, device=self.device),
            torch.tensor(tables, device=self.device),
            torch.tensor(meta.seq_lens, device=self.device),
        )
        ids = torch.tensor(meta.input_ids, device=self.device)
        pos = torch.tensor(meta.positions, device=self.device)
        return self.model(ids, pos, attn)
