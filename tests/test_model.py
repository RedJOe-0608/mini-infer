import torch

from mini_infer.attention import DecodeAttention, PrefillAttention, build_attention_metadata
from mini_infer.config import ModelConfig
from mini_infer.kv_cache import KVCacheManager
from mini_infer.model import Qwen3ForCausalLM
from mini_infer.request import Request
from mini_infer.scheduler import ScheduledRequest

TINY = ModelConfig(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=32)


def make_caches(config, num_blocks, block_size):
    shape = (num_blocks, block_size, config.num_key_value_heads, config.head_dim)
    return [(torch.zeros(shape), torch.zeros(shape)) for _ in range(config.num_hidden_layers)]


def run_step(model, caches, kv, req, n, block_size, decode=False):
    """Run the next n tokens of req through the model, then move its bookmark."""
    assert kv.allocate(req, n)
    meta = build_attention_metadata([ScheduledRequest(req, n)], block_size)
    if decode:
        attn = DecodeAttention(caches, torch.tensor(meta.slot_mapping),
                               torch.tensor(meta.block_tables), torch.tensor(meta.seq_lens))
    else:
        attn = PrefillAttention(caches, meta, "cpu")
    hidden = model(torch.tensor(meta.input_ids), torch.tensor(meta.positions), attn)
    req.num_computed_tokens += n
    return model.compute_logits(hidden)


def test_pieces_through_the_cache_match_one_full_pass():
    """10 tokens in one prefill must give the same logits as chunk 6 + chunk 2 +
    decode + decode, where every later piece only sees earlier ones via the cache."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(TINY, max_positions=64).eval()
    tokens = torch.randint(0, 100, (10,)).tolist()
    block_size = 4

    with torch.no_grad():
        full = run_step(model, make_caches(TINY, 8, block_size), KVCacheManager(8, block_size),
                        Request("full", tokens), 10, block_size)

        caches, kv, req = make_caches(TINY, 8, block_size), KVCacheManager(8, block_size), Request("pieces", tokens)
        pieces = [
            run_step(model, caches, kv, req, 6, block_size),               # positions 0-5
            run_step(model, caches, kv, req, 2, block_size),               # 6-7, crosses into block 2
            run_step(model, caches, kv, req, 1, block_size, decode=True),  # 8
            run_step(model, caches, kv, req, 1, block_size, decode=True),  # 9
        ]

    torch.testing.assert_close(torch.cat(pieces), full, rtol=1e-4, atol=1e-4)


def test_rope_scores_depend_only_on_distance():
    """After RoPE, q.k for positions (3, 1) equals q.k for (10, 8): both are 2 apart."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(TINY, max_positions=64)
    rope = model.model.layers[0].self_attn.rotary
    q, k = torch.randn(1, 1, 32), torch.randn(1, 1, 32)

    def score(pq, pk):
        return (rope(q, torch.tensor([pq])) * rope(k, torch.tensor([pk]))).sum()

    torch.testing.assert_close(score(3, 1), score(10, 8))
    assert not torch.allclose(score(3, 1), score(3, 2))
