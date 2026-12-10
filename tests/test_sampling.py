import torch

from mini_infer.sampling import sample

# vocab of 5: probabilities after softmax ~ [0.64, 0.24, 0.09, 0.03, 0.01]
LOGITS = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.0])


def draw(n, temperature=1.0, top_k=0, top_p=1.0):
    torch.manual_seed(0)
    return sample(LOGITS.repeat(n, 1), torch.full((n,), temperature), torch.full((n,), top_k),
                  torch.full((n,), top_p))


def test_filters_keep_only_the_allowed_tokens():
    assert set(draw(500, temperature=0.0).tolist()) == {0}         # greedy
    assert set(draw(500, top_k=1).tolist()) == {0}                 # top-1 = greedy
    assert set(draw(2000, top_k=2).tolist()) == {0, 1}             # never outside the top 2
    assert set(draw(2000, top_p=0.8).tolist()) == {0, 1}           # 0.64 < 0.8, 0.64 + 0.24 >= 0.8
    assert set(draw(2000).tolist()) == {0, 1, 2, 3, 4}             # no filter: everything possible


def test_draws_follow_the_probabilities():
    counts = torch.bincount(draw(20000), minlength=5).float() / 20000
    torch.testing.assert_close(counts, LOGITS.softmax(-1), atol=0.02, rtol=0)


def test_each_row_uses_its_own_settings():
    """One batch: a greedy row and a top-k row with different temperatures."""
    torch.manual_seed(0)
    logits = torch.stack([LOGITS, LOGITS.flip(0)])  # row 1's best token is 4
    out = sample(logits.repeat(200, 1), torch.tensor([0.0, 1.0]).repeat(200),
                 torch.tensor([0, 1]).repeat(200), torch.tensor([1.0, 1.0]).repeat(200))
    assert set(out[0::2].tolist()) == {0} and set(out[1::2].tolist()) == {4}
