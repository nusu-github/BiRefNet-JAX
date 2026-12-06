"""Weight loaders, PyTorch-to-NNX converters, and pretrained Hub registry.

Canonical import path: ``birefnet_jax.weights``.
"""

from birefnet_jax.weights._converters import WeightLoadReport, load_birefnet_weights
from birefnet_jax.weights._hub import (
    PRETRAINED_MODELS,
    PretrainedModelSpec,
    default_cache_dir,
    download_weights,
    load_pretrained,
)
from birefnet_jax.weights._pytorch_io import (
    load_nnx_safetensors,
    load_pytorch_state_dict,
    load_safetensors_state_dict,
    save_nnx_safetensors,
)

__all__ = [
    "PRETRAINED_MODELS",
    "PretrainedModelSpec",
    "WeightLoadReport",
    "default_cache_dir",
    "download_weights",
    "load_birefnet_weights",
    "load_nnx_safetensors",
    "load_pretrained",
    "load_pytorch_state_dict",
    "load_safetensors_state_dict",
    "save_nnx_safetensors",
]
