from mini_infer.kv_cache import KVCacheManager
from mini_infer.request import Request
from mini_infer.scheduler import Scheduler


def make_scheduler(num_blocks=20, block_size=4, max_num_seqs=4, max_num_batched_tokens=16):
    kv = KVCacheManager(num_blocks, block_size)
    return Scheduler(kv, max_num_seqs, max_num_batched_tokens)


def fake_model_step(batch, next_token=999):
    """What the engine will do after the model runs: move the bookmark, append a token."""
    for s in batch:
        s.req.num_computed_tokens += s.num_new_tokens
        if s.req.num_computed_tokens == s.req.num_tokens:
            s.req.token_ids.append(next_token)


def plan(batch):
    return [(s.req.request_id, s.num_new_tokens) for s in batch]


def test_prefill_then_decode():
    sched = make_scheduler()
    sched.add(Request("A", [1, 2, 3, 4, 5]))

    batch = sched.schedule()
    assert plan(batch) == [("A", 5)]  # whole prompt
    assert list(sched.waiting) == [] and [r.request_id for r in sched.running] == ["A"]
    fake_model_step(batch)

    assert plan(sched.schedule()) == [("A", 1)]  # decode


def test_running_go_first_then_waiting_fill_leftover_budget():
    sched = make_scheduler(max_num_batched_tokens=8)
    sched.add(Request("A", [1, 2, 3]))
    fake_model_step(sched.schedule())  # A is now decoding

    sched.add(Request("B", [1] * 7))
    batch = sched.schedule()
    assert plan(batch) == [("A", 1), ("B", 7)]  # 1 + 7 = 8 = budget


def test_seat_limit():
    sched = make_scheduler(max_num_seqs=2)
    for rid in "ABC":
        sched.add(Request(rid, [1, 2]))
    batch = sched.schedule()
    assert plan(batch) == [("A", 2), ("B", 2)]
    assert [r.request_id for r in sched.waiting] == ["C"]


def test_budget_blocks_big_prompt_and_keeps_fifo():
    sched = make_scheduler(max_num_batched_tokens=16)
    sched.add(Request("big", [1] * 20))   # never fits a 16-token budget (no chunking yet)
    sched.add(Request("small", [1, 2]))   # would fit, but must not jump the line
    assert sched.schedule() == []
    assert [r.request_id for r in sched.waiting] == ["big", "small"]


def test_out_of_blocks_stops_admission_without_side_effects():
    sched = make_scheduler(num_blocks=3, block_size=4)  # 2 usable blocks = 8 tokens
    sched.add(Request("A", [1] * 8))
    sched.add(Request("B", [1] * 4))
    batch = sched.schedule()
    assert plan(batch) == [("A", 8)]
    assert sched.waiting[0].request_id == "B"
    assert sched.waiting[0].block_ids == []


def test_finish_frees_seat_and_blocks_for_next_request():
    sched = make_scheduler(max_num_seqs=2)
    a, b, c = Request("A", [1, 2]), Request("B", [1, 2]), Request("C", [1, 2])
    for r in (a, b, c):
        sched.add(r)
    fake_model_step(sched.schedule())  # A, B admitted; C waits for a seat
    free_before = len(sched.kv.free_blocks)

    sched.finish(a)
    assert a.block_ids == [] and len(sched.kv.free_blocks) == free_before + 1

    assert plan(sched.schedule()) == [("B", 1), ("C", 2)]


def test_finish_while_waiting():
    sched = make_scheduler(max_num_seqs=1)
    a, b = Request("A", [1, 2]), Request("B", [1, 2])
    sched.add(a); sched.add(b)
    sched.schedule()
    sched.finish(b)  # e.g. user left before B ever started
    assert list(sched.waiting) == []


def test_trace_from_lesson():
    # budget 16, block size 4; A and B both cross a block boundary on this decode step
    sched = make_scheduler(block_size=4, max_num_batched_tokens=16)
    a, b = Request("A", [1] * 9), Request("B", [1] * 13)
    sched.kv.allocate(a, 8); a.num_computed_tokens = 8
    sched.kv.allocate(b, 12); b.num_computed_tokens = 12
    sched.running = [a, b]

    batch = sched.schedule()
    assert plan(batch) == [("A", 1), ("B", 1)]
    assert len(a.block_ids) == 3 and len(b.block_ids) == 4
