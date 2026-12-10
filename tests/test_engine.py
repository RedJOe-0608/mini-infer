import pytest
import torch

from mini_infer.attention import attend
from mini_infer.config import EngineConfig, ModelConfig
from mini_infer.engine import LLMEngine
from mini_infer.model import Qwen3ForCausalLM
from mini_infer.sampling import SamplingParams

TINY = ModelConfig(vocab_size=50, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=32)


def tiny_model():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(TINY, max_positions=128).eval()


def cpu_engine(model, num_blocks, max_num_batched_tokens, max_num_seqs=4):
    config = EngineConfig(device="cpu", dtype="float32", block_size=4, num_gpu_blocks=num_blocks,
                          max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens,
                          max_model_len=64, enforce_eager=True)
    return LLMEngine(config, model=model)


@torch.no_grad()
def naive_greedy(model, prompt, max_tokens):
    """No cache, no batching: recompute the whole sequence for every new token."""
    ids = list(prompt)
    device = model.lm_head.weight.device
    for _ in range(max_tokens):
        hidden = model(torch.tensor(ids, device=device), torch.arange(len(ids), device=device),
                       lambda layer, q, k, v: attend(q, k, v))
        ids.append(model.compute_logits(hidden[-1:]).argmax(-1).item())
    return ids[len(prompt):]


PROMPTS = [
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],   # shares its first 8 tokens (2 blocks) with the next one
    [1, 2, 3, 4, 5, 6, 7, 8, 20, 21],
    [30, 31, 32],
    [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 40, 41, 42, 43],
]


def test_engine_matches_naive_greedy_under_pressure():
    """Few KV blocks (preemption), a small token budget (chunked prefill), shared
    prefixes (prefix caching), prefills and decodes mixed: every output must
    still equal the cache-free reference."""
    model = tiny_model()
    params = SamplingParams(temperature=0.0, max_tokens=12)
    expected = [naive_greedy(model, p, 12) for p in PROMPTS]

    engine = cpu_engine(model, num_blocks=14, max_num_batched_tokens=8)
    results = engine.generate(PROMPTS, params)

    assert [r.output_ids for r in results] == expected
    assert all(r.finish_reason == "length" for r in results)
    # everything finished, so every block is back in the free list
    assert len(engine.kv.free_blocks) == 13 and not engine.has_unfinished()


def test_second_run_reuses_cached_prefix_and_gives_same_output():
    model = tiny_model()
    params = SamplingParams(temperature=0.0, max_tokens=6)
    engine = cpu_engine(model, num_blocks=30, max_num_batched_tokens=64)

    first = engine.generate([PROMPTS[0]], params)[0].output_ids
    engine.add_request(PROMPTS[0], params, request_id="again")
    req = engine.requests["again"]
    engine.step()  # admitted: the first 2 full blocks (8 tokens) come from the cache
    assert req.num_computed_tokens == len(PROMPTS[0])  # only the 3 uncached tokens ran
    while engine.has_unfinished():
        engine.step()
    assert req.output_ids == first


def test_stop_token_ends_generation():
    model = tiny_model()
    engine = cpu_engine(model, num_blocks=30, max_num_batched_tokens=64)
    expected = naive_greedy(model, PROMPTS[2], 12)
    stop = expected[3]
    out = engine.generate([PROMPTS[2]], SamplingParams(temperature=0.0, max_tokens=12, stop_token_ids=[stop]))[0]
    assert out.output_ids == expected[: expected.index(stop) + 1]
    assert out.finish_reason == "stop"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cuda_graphs_give_the_same_tokens_as_eager():
    """5 requests run in the size-8 graph (3 padding entries) and grow from 1 to
    7 blocks, moving from the width-4 graph to the width-16 graph on the way."""
    model = tiny_model().cuda()
    params = SamplingParams(temperature=0.0, max_tokens=20)
    prompts = PROMPTS + [[7, 8, 9]]
    expected = [naive_greedy(model, p, 20) for p in prompts]

    config = EngineConfig(device="cuda", dtype="float32", block_size=4, num_gpu_blocks=64, max_num_seqs=8,
                          max_num_batched_tokens=64, max_model_len=64)
    engine = LLMEngine(config, model=model)
    assert engine.runner.graphs  # captured
    assert [r.output_ids for r in engine.generate(prompts, params)] == expected
