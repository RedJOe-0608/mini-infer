from mini_infer.request import Request


def test_new_request_has_nothing_computed():
    req = Request("r1", [10, 11, 12, 13, 14, 15])
    assert req.prompt_len == 6
    assert req.num_tokens == 6
    assert req.num_computed_tokens == 0
    assert req.block_ids == []
    assert req.output_ids == []


def test_prompt_is_copied():
    prompt = [1, 2, 3]
    req = Request("r1", prompt)
    req.token_ids.append(4)
    assert prompt == [1, 2, 3]


def test_bookmark_after_prefill_and_decode():
    # 6-token prompt, fully prefilled, one token sampled and appended
    req = Request("r1", [10, 11, 12, 13, 14, 15])
    req.num_computed_tokens = 6
    req.token_ids.append(99)

    assert req.prompt_len == 6
    assert req.num_tokens == 7
    assert req.output_ids == [99]
    # next step runs exactly the one new token
    assert req.num_tokens - req.num_computed_tokens == 1

    # one decode step: feed 99 back in, sample 100
    req.num_computed_tokens += 1
    req.token_ids.append(100)
    assert req.output_ids == [99, 100]
    assert req.prompt_len == 6  # boundary never moves
