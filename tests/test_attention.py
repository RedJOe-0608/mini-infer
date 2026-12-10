import pytest

from mini_infer.attention import build_attention_metadata
from mini_infer.request import Request
from mini_infer.scheduler import ScheduledRequest


def test_prefill_and_decode_packed_together():
    """The A/B example from the glossary: one prefill and one decode in the same step."""
    a = Request("A", [11, 12, 13])
    a.block_ids = [7]

    b = Request("B", [21, 22, 23, 24, 25, 26])
    b.num_computed_tokens = 5
    b.block_ids = [2, 9]

    meta = build_attention_metadata([ScheduledRequest(a, 3), ScheduledRequest(b, 1)], block_size=4)

    assert meta.input_ids == [11, 12, 13, 26]
    assert meta.positions == [0, 1, 2, 5]
    assert meta.cu_seqlens_q == [0, 3, 4]
    assert meta.slot_mapping == [28, 29, 30, 37]
    assert meta.seq_lens == [3, 6]                 # one entry per request, not per token
    assert meta.block_tables == [[7], [2, 9]]


def test_chunk_crossing_a_block_boundary():
    """A prefill chunk that starts mid-request and spills into the next block."""
    c = Request("C", list(range(100, 110)))  # 10 tokens
    c.num_computed_tokens = 2
    c.block_ids = [5, 3]

    meta = build_attention_metadata([ScheduledRequest(c, 4)], block_size=4)

    assert meta.positions == [2, 3, 4, 5]
    assert meta.slot_mapping == [22, 23, 12, 13]  # block 5 rows 2,3 then block 3 rows 0,1


def test_write_kv_puts_each_token_in_its_slot():
    """The A/B example: slot_mapping [28, 29, 30, 37] -> block 7 offsets 0-2, block 9 offset 1."""
    import torch

    from mini_infer.attention import write_kv

    num_blocks, block_size, num_kv_heads, head_dim = 10, 4, 2, 3
    k_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
    v_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
    k = torch.arange(1, 4 * num_kv_heads * head_dim + 1, dtype=torch.float32).view(4, num_kv_heads, head_dim)
    v = -k

    write_kv(k_cache, v_cache, k, v, torch.tensor([28, 29, 30, 37]))

    # read back with (block, offset): the slots the metadata promised
    assert torch.equal(k_cache[7, 0], k[0])
    assert torch.equal(k_cache[7, 1], k[1])
    assert torch.equal(k_cache[7, 2], k[2])
    assert torch.equal(k_cache[9, 1], k[3])
    assert torch.equal(v_cache[9, 1], v[3])
    # nothing else was touched
    assert k_cache.abs().sum() == k.abs().sum()
    assert v_cache.abs().sum() == v.abs().sum()


def test_get_kv_reads_a_request_back_in_position_order():
    """Request B: block_table [2, 9], seq_len 6 -> slots 8, 9, 10, 11, 36, 37, in that order."""
    import torch

    from mini_infer.attention import get_kv, write_kv

    k_cache = torch.zeros(10, 4, 2, 3)
    v_cache = torch.zeros(10, 4, 2, 3)
    k = torch.arange(1, 6 * 2 * 3 + 1, dtype=torch.float32).view(6, 2, 3)  # B's positions 0..5
    write_kv(k_cache, v_cache, k, -k, torch.tensor([8, 9, 10, 11, 36, 37]))
    k_cache[5] = 99.0  # another request's block: must not be read

    got_k, got_v = get_kv(k_cache, v_cache, block_table=[2, 9], seq_len=6)

    assert got_k.shape == (6, 2, 3)  # empty slots 38, 39 cut off
    assert torch.equal(got_k, k)  # row = position
    assert torch.equal(got_v, -k)


@pytest.mark.parametrize("n, L", [(3, 3), (1, 6), (4, 6)])  # A: prefill, B: decode, C: chunk
def test_attend_matches_full_causal_attention(n, L):
    """Running only the last n tokens against all L cached ones must give the same
    outputs as running all L tokens with the textbook causal attention."""
    import torch
    import torch.nn.functional as F

    from mini_infer.attention import attend

    torch.manual_seed(0)
    num_heads, num_kv_heads, head_dim = 4, 2, 8
    q_all = torch.randn(L, num_heads, head_dim)  # queries of every position 0..L-1
    k = torch.randn(L, num_kv_heads, head_dim)
    v = torch.randn(L, num_kv_heads, head_dim)

    # reference: all L tokens at once, torch's built-in causal attention
    expected = F.scaled_dot_product_attention(
        q_all.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
        is_causal=True, enable_gqa=True,
    ).transpose(0, 1)

    got = attend(q_all[L - n:], k, v)  # only the new tokens' queries

    assert got.shape == (n, num_heads, head_dim)
    torch.testing.assert_close(got, expected[L - n:])


def test_paged_attention_a_and_b_in_one_batch():
    """The A/B batch: A is a fresh prefill (positions 0-2), B decodes position 5 with
    positions 0-4 already in the cache. Each request's outputs must equal textbook
    causal attention over that request alone, so A never sees B and B sees its past."""
    import torch
    import torch.nn.functional as F

    from mini_infer.attention import build_attention_metadata, paged_attention, write_kv

    torch.manual_seed(0)
    num_heads, num_kv_heads, head_dim, block_size = 4, 2, 8, 4

    def textbook(q, k, v):  # all positions of one request, starting at 0
        return F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True, enable_gqa=True
        ).transpose(0, 1)

    # every position's q, k, v for each request
    qA, kA, vA = torch.randn(3, num_heads, head_dim), torch.randn(3, num_kv_heads, head_dim), torch.randn(3, num_kv_heads, head_dim)
    qB, kB, vB = torch.randn(6, num_heads, head_dim), torch.randn(6, num_kv_heads, head_dim), torch.randn(6, num_kv_heads, head_dim)

    k_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)
    v_cache = torch.zeros(10, block_size, num_kv_heads, head_dim)
    # B's positions 0-4 were computed in earlier steps: blocks [2, 9] -> slots 8, 9, 10, 11, 36
    write_kv(k_cache, v_cache, kB[:5], vB[:5], torch.tensor([8, 9, 10, 11, 36]))

    a = Request("A", [11, 12, 13])
    a.block_ids = [7]
    b = Request("B", [21, 22, 23, 24, 25, 26])
    b.num_computed_tokens = 5
    b.block_ids = [2, 9]
    meta = build_attention_metadata([ScheduledRequest(a, 3), ScheduledRequest(b, 1)], block_size)

    # this step's new tokens, packed: A's 0, 1, 2 then B's 5
    q = torch.cat([qA, qB[5:]])
    k_new = torch.cat([kA, kB[5:]])
    v_new = torch.cat([vA, vB[5:]])

    out = paged_attention(q, k_new, v_new, k_cache, v_cache, meta)

    assert out.shape == (4, num_heads, head_dim)
    torch.testing.assert_close(out[0:3], textbook(qA, kA, vA))      # A
    torch.testing.assert_close(out[3:4], textbook(qB, kB, vB)[5:])  # B, position 5


def test_decode_attention_matches_paged_attention_with_padding():
    """Two decoding requests plus one padding entry (block table of block 0s,
    seq_len 1, writes to null slot 0): the real requests' outputs must equal
    the general paged_attention path."""
    import torch

    from mini_infer.attention import decode_attention, paged_attention

    torch.manual_seed(0)
    num_heads, num_kv_heads, head_dim, block_size = 4, 2, 8, 4
    shape = (10, block_size, num_kv_heads, head_dim)
    k_cache, v_cache = torch.randn(shape), torch.randn(shape)  # old tokens already in the cache

    a = Request("A", [1] * 3); a.num_computed_tokens = 2; a.block_ids = [7]      # decodes position 2
    b = Request("B", [1] * 6); b.num_computed_tokens = 5; b.block_ids = [2, 9]   # decodes position 5
    meta = build_attention_metadata([ScheduledRequest(a, 1), ScheduledRequest(b, 1)], block_size)

    q = torch.randn(3, num_heads, head_dim)  # third entry is padding
    k_new, v_new = torch.randn(3, num_kv_heads, head_dim), torch.randn(3, num_kv_heads, head_dim)

    expected = paged_attention(q[:2], k_new[:2], v_new[:2], k_cache.clone(), v_cache.clone(), meta)
    got = decode_attention(
        q, k_new, v_new, k_cache, v_cache,
        slot_mapping=torch.tensor(meta.slot_mapping + [0]),
        block_tables=torch.tensor([[7, 0], [2, 9], [0, 0]]),
        seq_lens=torch.tensor(meta.seq_lens + [1]),
    )
    torch.testing.assert_close(got[:2], expected)
