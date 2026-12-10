import torch
from dataclasses import dataclass
from mini_infer.scheduler import ScheduledRequest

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
        block_tables.append(s.req.block_ids)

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
    out = torch.softmax(scores, dim=-1) @ v                  # [heads, n, head_dim]
    return out.transpose(0, 1)                               # [n, heads, head_dim]

def paged_attention(q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                    k_cache: torch.Tensor, v_cache: torch.Tensor,
                    meta: AttentionMetadata) -> torch.Tensor:
    slot_mapping = torch.tensor(meta.slot_mapping, device=q.device)
    write_kv(k_cache, v_cache, k_new, v_new, slot_mapping)       # 1. write

    outputs = []
    for i in range(len(meta.seq_lens)):                          # 2. one request at a time
        start, end = meta.cu_seqlens_q[i], meta.cu_seqlens_q[i + 1]
        k, v = get_kv(k_cache, v_cache, meta.block_tables[i], meta.seq_lens[i])
        outputs.append(attend(q[start:end], k, v))
    return torch.cat(outputs)                                    # 3. join: [num_tokens, heads, head_dim]