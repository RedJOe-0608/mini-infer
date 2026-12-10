"""Turning next-token scores (logits) into a chosen token.

For each request, in order:
    logits / temperature  ->  keep the top_k highest  ->  keep the smallest set
    whose probabilities add up to top_p  ->  draw one token from what is left

temperature == 0 means greedy: always take the highest score.

All requests in the batch are sampled together with tensors, each with its
own temperature / top_k / top_p, so there is no Python loop per request.
"""

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    temperature: float = 1.0        # 0 = greedy; < 1 sharpens, > 1 flattens the distribution
    top_k: int = 0                  # keep only the k most likely tokens; 0 = off
    top_p: float = 1.0              # keep the most likely tokens until their probabilities add up to top_p; 1 = off
    max_tokens: int = 256           # stop after this many generated tokens
    stop_token_ids: list[int] = field(default_factory=list)  # extra tokens that end generation
    ignore_eos: bool = False        # keep going past end-of-sequence (benchmarks want fixed lengths)


def sample(logits: torch.Tensor, temperatures: torch.Tensor, top_ks: torch.Tensor,
           top_ps: torch.Tensor) -> torch.Tensor:
    """
    logits:       [N, vocab]  float32, one row per request that produces a token
    temperatures: [N]         float
    top_ks:       [N]         int, 0 = off
    top_ps:       [N]         float, 1.0 = off
    returns:      [N]         chosen token ids
    """
    greedy = logits.argmax(dim=-1)
    if bool((temperatures == 0).all()):
        return greedy  # nothing to draw

    # temperature 0 would divide by zero; those rows use `greedy` below anyway
    logits = logits / temperatures.clamp(min=1e-5)[:, None]

    # Sort each row from most to least likely. top-k and top-p are both
    # "keep a prefix of this sorted list", so one sort serves both.
    # Sorting all 151,936 scores is slow; when every row has a top_k, only
    # the best max(top_k) can ever be kept, so only those are sorted (topk).
    vocab = logits.shape[-1]
    if bool((top_ks > 0).all()):
        sorted_logits, sorted_ids = logits.topk(min(int(top_ks.max()), vocab), dim=-1)
    else:
        sorted_logits, sorted_ids = logits.sort(dim=-1, descending=True)
    rank = torch.arange(sorted_logits.shape[-1], device=logits.device)[None, :]  # [1, kept]: 0, 1, 2, ...

    k = torch.where(top_ks > 0, top_ks, vocab)                             # 0 -> keep all
    sorted_logits = sorted_logits.masked_fill(rank >= k[:, None], -torch.inf)

    probs = sorted_logits.softmax(dim=-1)
    # drop a token if the tokens before it already add up to top_p
    # (the most likely token is always kept, since nothing comes before it)
    before = probs.cumsum(dim=-1) - probs
    probs = probs.masked_fill(before >= top_ps[:, None], 0.0)

    # Draw one token per row in proportion to probs. Dividing by random
    # Exponential(1) noise and taking the argmax picks index i with probability
    # probs[i] / sum(probs) (so probs need not be renormalized), and unlike
    # torch.multinomial it never waits for the GPU.
    noise = torch.empty_like(probs).exponential_()
    choice = (probs / noise).argmax(dim=-1)                                # index into the sorted row
    sampled = sorted_ids.gather(-1, choice[:, None]).squeeze(-1)           # back to token ids

    return torch.where(temperatures == 0, greedy, sampled)
