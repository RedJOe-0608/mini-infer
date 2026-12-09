from dataclasses import dataclass

from mini_infer.scheduler import ScheduledRequest

@dataclass
class AttentionMetadata:
    input_ids: list[int]            # all tokens to run this step, packed into one list
    positions: list[int]            # each token's position inside its own request
    cu_seqlens_q: list[int]         # where each request starts in input_ids
    slot_mapping: list[int]         # where each token's K/V gets written in the cache

def build_attention_metadata(batch: list[ScheduledRequest], block_size:int) -> AttentionMetadata:
    input_ids:list[int]= []
    positions: list[int] = []
    cu_seqlens_q: list[int] = [0]
    slot_mapping: list[int] = []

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

    return AttentionMetadata(input_ids, positions, cu_seqlens_q, slot_mapping)