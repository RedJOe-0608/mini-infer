import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    """The shape of a Qwen3 model. Field names match Hugging Face's config.json."""

    vocab_size: int = 151936
    hidden_size: int = 1024              # length of each token's hidden state
    intermediate_size: int = 3072        # width of the MLP's middle layer
    num_hidden_layers: int = 28
    num_attention_heads: int = 16        # Q heads
    num_key_value_heads: int = 8         # K/V heads (each shared by 16 / 8 = 2 Q heads)
    head_dim: int = 128                  # NOT hidden_size // num_attention_heads in Qwen3
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True     # lm_head reuses embed_tokens' weight

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        """Read a Hugging Face config.json, keeping only the fields above."""
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        # newer configs nest rope_theta inside rope_parameters
        if "rope_theta" not in raw and isinstance(raw.get("rope_parameters"), dict):
            raw["rope_theta"] = raw["rope_parameters"].get("rope_theta", cls.rope_theta)
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class EngineConfig:
    """Knobs for the engine. Defaults are sized for a 4 GB GPU."""

    model: str = "Qwen/Qwen3-0.6B"       # Hugging Face repo id or a local folder
    block_size: int = 16                 # tokens per KV-cache block
    max_num_seqs: int = 16               # most requests running at once
    max_num_batched_tokens: int = 1024   # token budget per step (chunked prefill splits above this)
    max_model_len: int = 2048            # longest prompt + output we accept
    gpu_memory_utilization: float = 0.85 # share of the GPU we may fill (weights + activations + KV cache)
    num_gpu_blocks: int | None = None    # set to skip the memory measurement (tests, CPU)
    dtype: str = "bfloat16"
    device: str = "cuda"
    enforce_eager: bool = False          # True = never use CUDA graphs
