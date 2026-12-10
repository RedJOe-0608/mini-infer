"""Checks against the real Qwen3-0.6B. Skipped when it has not been downloaded
(run `uv run python -c "from mini_infer.loader import resolve_model_path; resolve_model_path('Qwen/Qwen3-0.6B')"`)."""

from pathlib import Path

import pytest
import torch
from huggingface_hub import try_to_load_from_cache

from mini_infer.attention import KVCaches, PrefillAttention, build_attention_metadata
from mini_infer.kv_cache import KVCacheManager
from mini_infer.loader import load_model
from mini_infer.request import Request
from mini_infer.scheduler import ScheduledRequest

MODEL = "Qwen/Qwen3-0.6B"

_config = try_to_load_from_cache(MODEL, "config.json")
MODEL_PATH = str(Path(_config).parent) if isinstance(_config, str) else None  # the cached snapshot folder

pytestmark = pytest.mark.skipif(MODEL_PATH is None, reason=f"{MODEL} not downloaded")

PROMPT = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374]  # 12 token ids


def our_logits(net, token_ids, device):
    block_size = 16
    config = net.config
    shape = (4, block_size, config.num_key_value_heads, config.head_dim)
    dtype = net.lm_head.weight.dtype
    caches: KVCaches = [(torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype, device=device))
                        for _ in range(config.num_hidden_layers)]
    req = Request("r", token_ids)
    KVCacheManager(4, block_size).allocate(req, len(token_ids))
    meta = build_attention_metadata([ScheduledRequest(req, len(token_ids))], block_size)
    with torch.no_grad():
        hidden = net(torch.tensor(meta.input_ids, device=device), torch.tensor(meta.positions, device=device),
                     PrefillAttention(caches, meta, device))
        return net.compute_logits(hidden)


def test_logits_match_hugging_face_in_float32():
    """Same weights, same prompt: every position's logits must match transformers'."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    with torch.no_grad():
        expected = hf(torch.tensor([PROMPT])).logits[0]
    del hf

    got = our_logits(load_model(MODEL_PATH, torch.float32, "cpu", max_positions=64), PROMPT, "cpu")
    torch.testing.assert_close(got, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bf16_on_gpu_predicts_the_same_tokens():
    """bf16 rounds differently, so compare the predicted next token, not exact logits."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        expected = hf(torch.tensor([PROMPT], device="cuda")).logits[0].float()
    del hf
    torch.cuda.empty_cache()

    got = our_logits(load_model(MODEL_PATH, torch.bfloat16, "cuda", max_positions=64), PROMPT, "cuda")
    assert (got.argmax(-1) == expected.argmax(-1)).float().mean() >= 0.9
    assert (got - expected).abs().max() < 1.0
