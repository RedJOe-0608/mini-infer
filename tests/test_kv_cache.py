from mini_infer.kv_cache import KVCacheManager
from mini_infer.request import Request


def make(num_tokens: int) -> Request:
    return Request("r", list(range(num_tokens)))


def test_block_zero_is_never_handed_out():
    kv = KVCacheManager(num_blocks=5, block_size=4)
    req = make(16)
    assert kv.allocate(req, 16)
    assert 0 not in req.block_ids
    assert len(req.block_ids) == 4


def test_prefill_rounds_up():
    # 10 tokens, block size 4 -> 3 blocks (the // bug would give 2)
    kv = KVCacheManager(num_blocks=10, block_size=4)
    req = make(10)
    assert kv.allocate(req, 10)
    assert len(req.block_ids) == 3


def test_decode_only_grabs_a_block_when_last_one_is_full():
    kv = KVCacheManager(num_blocks=10, block_size=4)
    req = make(10)
    kv.allocate(req, 10)
    req.num_computed_tokens = 10

    for expected_blocks in [3, 3, 4]:  # tokens 11, 12 fit; token 13 needs a new block
        assert kv.allocate(req, 1)
        req.num_computed_tokens += 1
        assert len(req.block_ids) == expected_blocks


def test_failed_allocate_changes_nothing():
    kv = KVCacheManager(num_blocks=3, block_size=4)  # 2 usable blocks
    req = make(12)
    assert not kv.allocate(req, 12)  # needs 3
    assert req.block_ids == []
    assert len(kv.free_blocks) == 2


def test_free_returns_blocks_and_no_block_is_shared():
    kv = KVCacheManager(num_blocks=5, block_size=4)
    a, b = make(8), make(8)
    assert kv.allocate(a, 8)
    assert kv.allocate(b, 8)
    assert not set(a.block_ids) & set(b.block_ids)

    kv.free(a)
    assert a.block_ids == []
    assert len(kv.free_blocks) == 2
    c = make(8)
    assert kv.allocate(c, 8)
    assert not set(b.block_ids) & set(c.block_ids)
