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


def test_chunk_crossing_a_block_boundary():
    """A prefill chunk that starts mid-request and spills into the next block."""
    c = Request("C", list(range(100, 110)))  # 10 tokens
    c.num_computed_tokens = 2
    c.block_ids = [5, 3]

    meta = build_attention_metadata([ScheduledRequest(c, 4)], block_size=4)

    assert meta.positions == [2, 3, 4, 5]
    assert meta.slot_mapping == [22, 23, 12, 13]  # block 5 rows 2,3 then block 3 rows 0,1
