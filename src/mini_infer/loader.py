"""Load a Hugging Face Qwen3 checkpoint into our model.

    "Qwen/Qwen3-0.6B" -> download (once) -> config.json + *.safetensors
                      -> Qwen3ForCausalLM built directly on the GPU in bf16
                      -> each tensor in the checkpoint copied into the
                         parameter with the same name
"""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from mini_infer.config import ModelConfig
from mini_infer.model import Qwen3ForCausalLM


def resolve_model_path(model: str) -> Path:
    """A local folder is used as is; anything else is a Hugging Face repo id,
    downloaded into the Hugging Face cache on first use."""
    if Path(model).is_dir():
        return Path(model)
    return Path(snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt"]))


def load_model(model: str, dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cuda",
               max_positions: int | None = None) -> Qwen3ForCausalLM:
    path = resolve_model_path(model)
    config = ModelConfig.from_json(path / "config.json")

    # Build the model straight on the target device and dtype: building it on
    # the CPU in float32 first would need 4x the memory of the bf16 weights.
    # The random initial values are overwritten below.
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            net = Qwen3ForCausalLM(config, max_positions)
    finally:
        torch.set_default_dtype(default_dtype)

    params = dict(net.named_parameters())  # tied lm_head.weight appears once, under embed_tokens
    loaded: set[str] = set()
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device=str(device)) as f:
            for name in f.keys():
                if name == "lm_head.weight" and config.tie_word_embeddings:
                    continue  # same matrix as model.embed_tokens.weight
                if name not in params:
                    raise KeyError(f"checkpoint has {name}, which the model does not")
                params[name].data.copy_(f.get_tensor(name))
                loaded.add(name)

    missing = set(params) - loaded
    if missing:
        raise KeyError(f"checkpoint is missing {sorted(missing)[:5]} (and {max(0, len(missing) - 5)} more)")
    return net.eval()
