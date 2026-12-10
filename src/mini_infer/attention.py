"""Paged attention: the KV cache lives in fixed-size blocks, and each request
reads its K/V through its own list of block numbers (block_ids).

Two ways to run it, picked by the model runner each step:

- PrefillAttention: any mix of prefills, chunks and decodes. Loops over the
  requests (paged_attention). Shapes change every step.
- DecodeAttention: every request has exactly one new token. One vectorized
  call for the whole batch with fixed shapes, so it can be captured in a CUDA
  graph (model_runner.py).
"""

from dataclasses import dataclass

import torch

from mini_infer.scheduler import ScheduledRequest

# one (k_cache, v_cache) pair per layer, each [num_blocks, block_size, num_kv_heads, head_dim]
KVCaches = list[tuple[torch.Tensor, torch.Tensor]]

@dataclass
class AttentionMetadata:
    input_ids: list[int]            # all tokens to run this step, packed into one list
    positions: list[int]            # each token's position inside its own request
    cu_seqlens_q: list[int]         # where each request starts in input_ids
    slot_mapping: list[int]         # where each token's K/V gets written in the cache
    seq_lens: list[int]             #per request: tokens to read (old + new; new ones are written just before reading)
    block_tables: list[list[int]]  # per request: its block_ids
    

def build_attention_metadata(batch: list[ScheduledRequest], block_size:int) -> AttentionMetadata:
    input_ids:list[int]= []
    positions: list[int] = []
    cu_seqlens_q: list[int] = [0]
    slot_mapping: list[int] = []
    seq_lens: list[int] = []
    block_tables: list[list[int]] = []
   
    for s in batch: # s means "scheduled"
        start = s.req.num_computed_tokens   # first position to run this step
        end = start + s.num_new_tokens

        input_ids.extend(s.req.token_ids[start : end])
        positions.extend(range(start, end))
        cu_seqlens_q.append(cu_seqlens_q[-1] + s.num_new_tokens)
        for pos in range(start, end):
            block = s.req.block_ids[pos // block_size]  # which block holds this position
            offset = pos % block_size                   # which place inside that block
            slot_mapping.append(block * block_size + offset)
        seq_lens.append(end)
        block_tables.append(list(s.req.block_ids))  # a copy: the scheduler may append to block_ids later

    return AttentionMetadata(input_ids, positions, cu_seqlens_q, slot_mapping, seq_lens, block_tables)

def write_kv(k_cache: torch.Tensor, v_cache: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    num_kv_heads, head_dim = k_cache.shape[2], k_cache.shape[3]
    k_cache.view(-1, num_kv_heads, head_dim)[slot_mapping] = k
    v_cache.view(-1, num_kv_heads, head_dim)[slot_mapping] = v

def get_kv(k_cache: torch.Tensor, v_cache: torch.Tensor, block_table: list[int], seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    num_kv_heads, head_dim = k_cache.shape[2], k_cache.shape[3]
    k = k_cache[block_table].view(-1, num_kv_heads, head_dim)[:seq_len]
    v = v_cache[block_table].view(-1, num_kv_heads, head_dim)[:seq_len]
    return k, v

def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    n, L = q.shape[0], k.shape[0]       # n is the number of new tokens and L is the number of all tokens
    q_pos = torch.arange(L - n, L, device=q.device)     # positions of new tokens
    k_pos = torch.arange(L, device=q.device)            # positions of all tokens
    # mask[i][j]: may Q[i] look at K[j]?  (its position >= that position)
    # Example, request C (n=4, L=6):
    #   q_pos = [2, 3, 4, 5]                 shape [4]
    #   k_pos = [0, 1, 2, 3, 4, 5]           shape [6]
    #   q_pos[:, None] = [[2], [3], [4], [5]]       shape [4, 1]
    #   k_pos[None, :] = [[0, 1, 2, 3, 4, 5]]       shape [1, 6]
    #   >= stretches both to [4, 6] (broadcasting), then compares item by item:
    #     [[2,2,2,2,2,2],      [[0,1,2,3,4,5],      [[T,T,T,F,F,F],   Q[0] = position 2
    #      [3,3,3,3,3,3],  >=   [0,1,2,3,4,5],  =    [T,T,T,T,F,F],   Q[1] = position 3
    #      [4,4,4,4,4,4],       [0,1,2,3,4,5],       [T,T,T,T,T,F],   Q[2] = position 4
    #      [5,5,5,5,5,5]]       [0,1,2,3,4,5]]       [T,T,T,T,T,T]]   Q[3] = position 5
    mask = q_pos[:, None] >= k_pos[None, :]   

    group = q.shape[1] // k.shape[1]               # 16 Q heads / 8 K/V heads = 2
    k = k.repeat_interleave(group, dim=1)          # [L, num_heads, head_dim]
    v = v.repeat_interleave(group, dim=1)
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)   # [heads, tokens, head_dim]

    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5    # [heads, n, L]
    scores = scores.masked_fill(~mask, -torch.inf)           # ~mask: True where blocked
    probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)  # softmax in float32: bf16 is too coarse for it
    out = probs @ v                                          # [heads, n, head_dim]
    return out.transpose(0, 1)                               # [n, heads, head_dim]

def paged_attention(q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                    k_cache: torch.Tensor, v_cache: torch.Tensor,
                    meta: AttentionMetadata, slot_mapping: torch.Tensor | None = None) -> torch.Tensor:
    # the runner passes slot_mapping already on the GPU, so it is not rebuilt in every layer
    if slot_mapping is None:
        slot_mapping = torch.tensor(meta.slot_mapping, device=q.device)
    write_kv(k_cache, v_cache, k_new, v_new, slot_mapping)       # 1. write

    outputs = []
    for i in range(len(meta.seq_lens)):                          # 2. one request at a time
        start, end = meta.cu_seqlens_q[i], meta.cu_seqlens_q[i + 1]
        k, v = get_kv(k_cache, v_cache, meta.block_tables[i], meta.seq_lens[i])
        outputs.append(attend(q[start:end], k, v))
    return torch.cat(outputs)                                    # 3. join: [num_tokens, heads, head_dim]


def decode_attention(q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                     k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor,
                     block_tables: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
    """Attention when every request has exactly one new token (pure decode).

    q:            [B, num_heads, head_dim]       one query per request
    k_new, v_new: [B, num_kv_heads, head_dim]
    slot_mapping: [B]                            where each new K/V is written
    block_tables: [B, max_blocks]                block_ids, padded with block 0
    seq_lens:     [B]                            tokens to read per request

    Same three steps as paged_attention (write, read, attend), but for all
    requests at once instead of a loop. Every request reads max_blocks blocks;
    positions >= seq_len are masked out. Because shapes depend only on B and
    max_blocks, the same CUDA graph can be replayed every decode step.

    No causal shift is needed: the single new token is the last position, so
    it may look at every position below seq_len.
    """
    write_kv(k_cache, v_cache, k_new, v_new, slot_mapping)

    B, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    # [B, max_blocks] -> [B, max_blocks, block_size, kv_heads, head_dim] -> [B, L, kv_heads, head_dim]
    k = k_cache[block_tables].flatten(1, 2)
    v = v_cache[block_tables].flatten(1, 2)
    L = k.shape[1]

    mask = torch.arange(L, device=q.device)[None, :] < seq_lens[:, None]  # [B, L]

    # group Q heads by the K/V head they share: Q head h uses K/V head h // group,
    # the same pairing as repeat_interleave in attend, without copying K/V
    group = num_heads // num_kv_heads
    q = q.view(B, num_kv_heads, group, head_dim)
    scores = torch.einsum("bkgd,blkd->bkgl", q, k) / head_dim ** 0.5  # [B, kv_heads, group, L]
    scores = scores.masked_fill(~mask[:, None, None, :], -torch.inf)
    probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)
    out = torch.einsum("bkgl,blkd->bkgd", probs, v)                   # [B, kv_heads, group, head_dim]
    return out.reshape(B, num_heads, head_dim)


class PrefillAttention:
    """The model's attention function for a general step (see model.AttentionFn)."""

    def __init__(self, kv_caches: KVCaches, meta: AttentionMetadata, device: torch.device | str):
        self.kv_caches = kv_caches
        self.meta = meta
        self.slot_mapping = torch.tensor(meta.slot_mapping, device=device)  # built once, used by all layers

    def __call__(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        k_cache, v_cache = self.kv_caches[layer_idx]
        return paged_attention(q, k, v, k_cache, v_cache, self.meta, self.slot_mapping)


class DecodeAttention:
    """The model's attention function for a pure-decode step. Holds tensors, not
    lists, so a CUDA graph can capture it and later replays read new values
    copied into the same tensors."""

    def __init__(self, kv_caches: KVCaches, slot_mapping: torch.Tensor,
                 block_tables: torch.Tensor, seq_lens: torch.Tensor):
        self.kv_caches = kv_caches
        self.slot_mapping = slot_mapping
        self.block_tables = block_tables
        self.seq_lens = seq_lens

    def __call__(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        k_cache, v_cache = self.kv_caches[layer_idx]
        return decode_attention(q, k, v, k_cache, v_cache, self.slot_mapping, self.block_tables, self.seq_lens)
