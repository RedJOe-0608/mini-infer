from mini_infer.kv_cache import KVCacheManager, compute_block_hash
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


# ---- ref counts (concept 6, piece 1-2) ----


def test_allocate_sets_ref_count_to_one_and_free_brings_it_back_to_zero():
    kv = KVCacheManager(num_blocks=6, block_size=4)
    req = make(8)
    assert kv.allocate(req, 8)
    blocks = list(req.block_ids)
    assert [kv.ref_count[b] for b in blocks] == [1, 1]

    kv.free(req)
    assert [kv.ref_count[b] for b in blocks] == [0, 0]
    assert all(kv.ref_count[b] == 0 for b in kv.free_blocks)


def test_shared_block_is_only_freed_by_its_last_user():
    # Sharing (lookup) is not built yet, so share block 1 by hand,
    # the way piece 3 will: add it to B's block_ids and count B as a user.
    kv = KVCacheManager(num_blocks=6, block_size=4)  # free: [1, 2, 3, 4, 5]
    a, b = make(8), make(4)
    assert kv.allocate(a, 8)  # a.block_ids == [1, 2]
    b.block_ids.append(1)
    kv.ref_count[1] += 1
    assert kv.ref_count == [0, 2, 1, 0, 0, 0]

    kv.free(a)
    assert kv.ref_count == [0, 1, 0, 0, 0, 0]
    assert list(kv.free_blocks) == [3, 4, 5, 2]  # block 1 still in use by B

    kv.free(b)
    assert kv.ref_count == [0, 0, 0, 0, 0, 0]
    assert list(kv.free_blocks) == [3, 4, 5, 2, 1]


def test_shared_block_is_never_handed_to_a_new_request():
    kv = KVCacheManager(num_blocks=4, block_size=4)  # free: [1, 2, 3]
    a, b, c = make(4), make(4), make(12)
    assert kv.allocate(a, 4)  # a gets block 1
    b.block_ids.append(1)
    kv.ref_count[1] += 1

    kv.free(a)  # block 1 is still B's
    assert not kv.allocate(c, 12)  # needs 3 blocks, only 2 truly free
    assert kv.allocate(c, 8)
    assert 1 not in c.block_ids


# ---- block hashes (concept 6, step 2) ----


def test_same_prefix_gives_same_keys_and_one_different_token_changes_all_later_keys():
    x = [11, 12, 13, 14]
    x1 = compute_block_hash(None, x)
    assert x1 == compute_block_hash(None, [11, 12, 13, 14])
    x2 = compute_block_hash(x1, [15, 16, 17, 18])

    # Z: second block has the same tokens as X's, but the first block differs
    z1 = compute_block_hash(None, [99, 12, 13, 14])
    z2 = compute_block_hash(z1, [15, 16, 17, 18])
    assert z1 != x1
    assert z2 != x2


def computed(kv: KVCacheManager, req: Request, n: int) -> None:
    """What the engine will do: allocate, run the model (skipped), move the
    bookmark, then hand out keys."""
    assert kv.allocate(req, n)
    req.num_computed_tokens += n
    kv.cache_full_blocks(req)


def test_cache_full_blocks_keys_only_full_computed_blocks_and_never_twice():
    kv = KVCacheManager(num_blocks=6, block_size=4)
    req = Request("r", list(range(100, 110)))  # 10-token prompt

    computed(kv, req, 6)  # chunk 1: bookmark 6 -> 1 full block
    assert len(req.block_hashes) == 1
    computed(kv, req, 4)  # chunk 2: bookmark 10 -> 2 full blocks
    assert len(req.block_hashes) == 2

    k0 = compute_block_hash(None, [100, 101, 102, 103])
    k1 = compute_block_hash(k0, [104, 105, 106, 107])
    assert req.block_hashes == [k0, k1]

    b0, b1, b2 = req.block_ids
    assert kv.hash_to_block == {k0: b0, k1: b1}
    assert kv.block_hash[b0] == k0
    assert kv.block_hash[b1] == k1
    assert kv.block_hash[b2] is None  # holds 2 tokens: not full, no key

    # decode: token 110 sampled (in token_ids, no K/V yet) -> nothing new
    req.token_ids.append(110)
    kv.cache_full_blocks(req)
    assert req.block_hashes == [k0, k1]

    # bookmark 10 -> 12: block 2 becomes full (tokens 8-11)
    req.token_ids.append(111)
    computed(kv, req, 2)
    k2 = compute_block_hash(k1, [108, 109, 110, 111])
    assert req.block_hashes == [k0, k1, k2]
    assert kv.hash_to_block[k2] == b2


# ---- use_cached_prefix and eviction (concept 6, step 3) ----


def test_cached_prefix_is_shared_and_bookmark_counts_tokens():
    kv = KVCacheManager(num_blocks=6, block_size=4)  # free: [1..5]
    a = Request("a", list(range(100, 110)))  # 10 tokens
    computed(kv, a, 10)  # blocks [1, 2, 3]; 1 and 2 are full and keyed

    b = Request("b", list(range(100, 108)) + [7, 7, 7])  # same first 8 tokens
    kv.use_cached_prefix(b)

    assert b.block_ids == [1, 2]
    assert b.block_hashes == a.block_hashes
    assert b.num_computed_tokens == 8  # tokens, not blocks
    assert kv.ref_count[1] == 2 and kv.ref_count[2] == 2
    assert list(kv.free_blocks) == [4, 5]  # A still uses them: nothing to remove

    # only the 3 new tokens need room: 11 tokens -> 3 blocks, has 2 -> 1 more
    assert kv.allocate(b, 3)
    assert b.block_ids == [1, 2, 4]




def test_reusing_a_freed_block_takes_it_out_of_free_blocks():
    kv = KVCacheManager(num_blocks=6, block_size=4)
    a = Request("a", list(range(100, 110)))
    computed(kv, a, 10)  # blocks [1, 2, 3]
    kv.free(a)
    assert list(kv.free_blocks) == [4, 5, 1, 2, 3]

    b = Request("b", list(range(100, 108)) + [7])
    kv.use_cached_prefix(b)

    assert b.block_ids == [1, 2]
    assert kv.ref_count[1] == 1 and kv.ref_count[2] == 1
    assert list(kv.free_blocks) == [4, 5, 3]

    c = make(12)
    assert kv.allocate(c, 12)  # takes every truly free block
    assert sorted(c.block_ids) == [3, 4, 5]
    assert not kv.allocate(make(4), 4)  # 1 and 2 are B's, not up for grabs



def test_evicting_one_copy_of_a_key_keeps_the_other():
    kv = KVCacheManager(num_blocks=6, block_size=4)  # free: [1..5]
    a = Request("a", [11, 12, 13, 14, 15])
    b = Request("b", [11, 12, 13, 14, 15])
    computed(kv, a, 5)  # blocks [1, 2], block 1 keyed
    computed(kv, b, 5)  # blocks [3, 4], block 3 gets the same key
    key = a.block_hashes[0]
    assert kv.hash_to_block == {key: 3}

    kv.free(a)  # free: [5, 1, 2]
    assert kv.allocate(make(12), 12)  # overwrites block 1

    assert kv.block_hash[1] is None
    assert kv.hash_to_block == {key: 3}  # block 3 still holds that prefix

    d = Request("d", [11, 12, 13, 14, 99])
    kv.use_cached_prefix(d)
    assert d.block_ids == [3]
