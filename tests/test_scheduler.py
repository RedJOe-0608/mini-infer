from mini_infer.kv_cache import KVCacheManager
from mini_infer.request import Request
from mini_infer.scheduler import Scheduler


def make_scheduler(num_blocks=20, block_size=4, max_num_seqs=4, max_num_batched_tokens=16):
    kv = KVCacheManager(num_blocks, block_size)
    return Scheduler(kv, max_num_seqs, max_num_batched_tokens)


def fake_model_step(batch, next_token=999):
    """What the engine will do after the model runs: move the bookmark, append a token."""
    for s in batch:
        keep = s.produces_token  # must be read BEFORE the bookmark moves
        s.req.num_computed_tokens += s.num_new_tokens
        if keep:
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


def test_chunked_prefill_splits_big_prompt():
    sched = make_scheduler(max_num_batched_tokens=16)
    sched.add(Request("big", [1] * 20))
    sched.add(Request("small", [1, 2]))

    batch = sched.schedule()
    assert plan(batch) == [("big", 16)]  # budget used up, small waits its turn
    fake_model_step(batch)

    batch = sched.schedule()
    assert plan(batch) == [("big", 4), ("small", 2)]  # rest of the prompt, then small
    fake_model_step(batch)

    assert plan(sched.schedule()) == [("big", 1), ("small", 1)]  # both decoding


def test_chunked_prefill_trace_from_lesson():
    sched = make_scheduler(max_num_batched_tokens=16)
    sched.add(Request("A", [1, 2]))
    fake_model_step(sched.schedule())  # A now decoding
    sched.add(Request("B", [1] * 30))

    expected = [[("A", 1), ("B", 15)], [("A", 1), ("B", 15)], [("A", 1), ("B", 1)]]
    for step in expected:
        batch = sched.schedule()
        assert plan(batch) == step
        fake_model_step(batch)


def test_only_the_last_chunk_produces_a_token():
    sched = make_scheduler(max_num_batched_tokens=16)
    sched.add(Request("B", [1] * 30))

    batch = sched.schedule()
    assert [s.produces_token for s in batch] == [False]  # 0-15 of 30: junk prediction
    fake_model_step(batch)
    assert sched.running[0].num_tokens == 30  # nothing appended mid-prompt

    batch = sched.schedule()
    assert [s.produces_token for s in batch] == [True]  # reaches the end
    fake_model_step(batch)

    assert [s.produces_token for s in sched.schedule()] == [True]  # decode always does


def test_no_zero_token_admission_when_budget_is_spent():
    sched = make_scheduler(max_num_batched_tokens=4)
    sched.add(Request("A", [1] * 4))
    sched.add(Request("B", [1, 2]))
    assert plan(sched.schedule()) == [("A", 4)]
    assert [r.request_id for r in sched.waiting] == ["B"]  # not admitted with n = 0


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


def running_request(sched, rid, num_tokens, num_computed):
    """A request that is already running with num_computed tokens in the cache."""
    req = Request(rid, [1] * num_tokens)
    assert sched.kv.allocate(req, num_computed)
    req.num_computed_tokens = num_computed
    sched.running.append(req)
    return req


def test_preemption_breaks_deadlock():
    # lesson example: 6 usable blocks, A/B/C each own 2 full blocks and need a 3rd
    sched = make_scheduler(num_blocks=7, block_size=4)
    a, b, c = (running_request(sched, rid, 9, 8) for rid in "ABC")
    assert len(sched.kv.free_blocks) == 0

    batch = sched.schedule()
    assert plan(batch) == [("A", 1), ("B", 1)]
    assert sched.running == [a, b]
    assert list(sched.waiting) == [c]
    # C keeps its tokens, loses its K/V
    assert c.num_tokens == 9 and c.num_computed_tokens == 0 and c.block_ids == []


def test_request_preempts_itself_when_it_is_the_newest():
    sched = make_scheduler(num_blocks=3, block_size=4)  # 2 usable blocks
    a = running_request(sched, "A", 9, 8)               # owns both, needs a 3rd
    assert sched.schedule() == []
    assert sched.running == [] and list(sched.waiting) == [a]


def test_no_admission_in_a_step_with_preemption():
    # thrash scenario: without the flag, C would be re-admitted with a 4-token chunk
    sched = make_scheduler(num_blocks=7, block_size=4, max_num_batched_tokens=5)
    a = running_request(sched, "A", 17, 16)  # owns 4 blocks, needs a 5th
    c = running_request(sched, "C", 12, 8)   # owns 2 blocks, mid-prompt

    batch = sched.schedule()
    assert plan(batch) == [("A", 1)]
    assert list(sched.waiting) == [c]
    assert len(sched.kv.free_blocks) == 1  # a block is free, but C stays out this step


def test_preempted_request_resumes_where_it_left_off():
    sched = make_scheduler(num_blocks=7, block_size=4)
    a, b, c = (running_request(sched, rid, 9, 8) for rid in "ABC")
    fake_model_step(sched.schedule())  # C preempted
    sched.finish(a)                    # frees 3 blocks

    batch = sched.schedule()
    assert plan(batch) == [("B", 1), ("C", 9)]  # C recomputes all 9 tokens
    assert batch[1].produces_token              # and continues generating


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
