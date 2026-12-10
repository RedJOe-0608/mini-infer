"""Qwen3 (dense) in plain PyTorch.

One forward pass runs only this step's new tokens, all requests packed into
one sequence of T tokens (the same packing as AttentionMetadata.input_ids).
There is no batch dimension: every tensor is [T, ...].

    input_ids [T] -> embed -> 28 x DecoderLayer -> norm -> hidden [T, hidden_size]
    hidden    [T, hidden_size] -> lm_head -> logits [T, vocab_size]

Attention reads and writes the KV cache, so the model does not do it itself:
the caller passes `attn`, a function (layer_idx, q, k, v) -> out that knows
this step's cache and metadata (see attention.PrefillAttention / DecodeAttention).

Module and parameter names match Hugging Face's checkpoint, so the weights in
model.safetensors load straight into this model (loader.py).
"""

from typing import Callable

import torch
from torch import nn

from mini_infer.config import ModelConfig

# (layer_idx, q [T, heads, head_dim], k [T, kv_heads, head_dim], v [T, kv_heads, head_dim]) -> [T, heads, head_dim]
AttentionFn = Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight, over the last dimension.

    Unlike LayerNorm there is no mean subtraction and no bias. The math runs in
    float32 because squaring bf16 numbers loses too much precision.
    """

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    """RoPE: rotates q and k by an angle that depends on the token's position.

    The head_dim numbers are split into two halves, x1 = x[:64] and x2 = x[64:];
    pair i is (x1[i], x2[i]) and is rotated by angle position * freq[i]:

        x1' = x1 * cos - x2 * sin
        x2' = x2 * cos + x1 * sin

    After this, q . k depends only on how far apart the two positions are,
    which is how attention knows token order. It is also why the engine must
    pass each token's real position (AttentionMetadata.positions, e.g.
    [0, 1, 2, 5]), not its index in the packed batch.

    cos and sin for every position are computed once up front.
    """

    def __init__(self, head_dim: int, max_positions: int, theta: float):
        super().__init__()
        # freq[i] = theta^(-2i / head_dim): fast-turning pairs first, slow ones last
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(max_positions, dtype=torch.float32), inv_freq)  # [max_pos, head_dim / 2]
        # not saved in the state dict: it is derived from the config, not trained
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # x: [T, heads, head_dim]; positions: [T]
        cos = self.cos[positions].unsqueeze(1)  # [T, 1, head_dim / 2]: same angle for every head
        sin = self.sin[positions].unsqueeze(1)
        x1, x2 = x.float().chunk(2, dim=-1)
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return out.to(x.dtype)


class Attention(nn.Module):
    """Projections around the paged attention.

    hidden -> q, k, v -> per-head RMSNorm on q and k (Qwen3) -> RoPE
           -> attn(...) writes k, v to the cache and attends -> o_proj
    """

    def __init__(self, config: ModelConfig, layer_idx: int, rotary: RotaryEmbedding):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary = rotary  # shared by all layers

        h, d = config.hidden_size, config.head_dim
        self.q_proj = nn.Linear(h, self.num_heads * d, bias=False)     # 1024 -> 2048
        self.k_proj = nn.Linear(h, self.num_kv_heads * d, bias=False)  # 1024 -> 1024
        self.v_proj = nn.Linear(h, self.num_kv_heads * d, bias=False)  # 1024 -> 1024
        self.o_proj = nn.Linear(self.num_heads * d, h, bias=False)     # 2048 -> 1024
        # Qwen3 normalizes each head's q and k before RoPE; keeps attention scores in range
        self.q_norm = RMSNorm(d, config.rms_norm_eps)
        self.k_norm = RMSNorm(d, config.rms_norm_eps)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, attn: AttentionFn) -> torch.Tensor:
        T = x.shape[0]
        q = self.q_proj(x).view(T, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(T, self.num_kv_heads, self.head_dim)

        q = self.rotary(self.q_norm(q), positions)
        k = self.rotary(self.k_norm(k), positions)

        out = attn(self.layer_idx, q, k, v)  # [T, heads, head_dim]
        return self.o_proj(out.reshape(T, self.num_heads * self.head_dim))


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x)). gate decides how much of up passes through."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        h, i = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """x = x + attention(norm(x)); x = x + mlp(norm(x))  (pre-norm residual block)."""

    def __init__(self, config: ModelConfig, layer_idx: int, rotary: RotaryEmbedding):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config, layer_idx, rotary)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, attn: AttentionFn) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), positions, attn)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(nn.Module):
    def __init__(self, config: ModelConfig, max_positions: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        rotary = RotaryEmbedding(config.head_dim, max_positions, config.rope_theta)
        self.layers = nn.ModuleList(DecoderLayer(config, i, rotary) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, attn: AttentionFn) -> torch.Tensor:
        x = self.embed_tokens(input_ids)  # [T, hidden_size]
        for layer in self.layers:
            x = layer(x, positions, attn)
        return self.norm(x)


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: ModelConfig, max_positions: int | None = None):
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config, max_positions or config.max_position_embeddings)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            # the same [vocab, hidden] matrix turns ids into vectors and vectors into scores
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, attn: AttentionFn) -> torch.Tensor:
        """input_ids, positions: [T] -> hidden states [T, hidden_size]."""
        return self.model(input_ids, positions, attn)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden [N, hidden_size] -> next-token scores [N, vocab_size], in float32 for sampling."""
        return self.lm_head(hidden).float()
