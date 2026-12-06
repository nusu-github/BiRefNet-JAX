"""Clean loader and weight-transfer helpers for upstream PyTorch BiRefNet modules.

Imports directly from ``_references/BiRefNet`` without duplicating upstream code.
Installs minimal runtime shims for optional packages (``einops``, ``kornia``) only
when those packages are not installed in the active Python environment.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn as nn
from flax import nnx
from torch.nn import functional as torch_f

from birefnet_jax.backbones import DropPath
from birefnet_jax.weights import load_birefnet_weights

if TYPE_CHECKING:
    from collections.abc import Generator

    from birefnet_jax.models import BiRefNet

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = REPO_ROOT / "_references" / "BiRefNet"


def _install_einops_shim_if_missing() -> None:
    """Register a minimal ``einops.rearrange`` shim only if ``einops`` is absent."""
    if "einops" in sys.modules or importlib.util.find_spec("einops") is not None:
        return

    def rearrange(tensor: torch.Tensor, pattern: str, **axes: int) -> torch.Tensor:
        norm = " ".join(pattern.split())
        if norm == "b c (hg h) (wg w) -> b (c hg wg) h w":
            hg = axes["hg"]
            wg = axes["wg"]
            b, c, h_full, w_full = tensor.shape
            h = h_full // hg
            w = w_full // wg
            return (
                tensor.reshape(b, c, hg, h, wg, w)
                .permute(0, 1, 2, 4, 3, 5)
                .contiguous()
                .reshape(b, c * hg * wg, h, w)
            )
        if norm == "b c (hg h) (wg w) -> (b hg wg) c h w":
            hg = axes["hg"]
            wg = axes["wg"]
            b, c, h_full, w_full = tensor.shape
            h = h_full // hg
            w = w_full // wg
            return (
                tensor.reshape(b, c, hg, h, wg, w)
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
                .reshape(b * hg * wg, c, h, w)
            )
        if norm == "(b hg wg) c h w -> b c (hg h) (wg w)":
            hg = axes["hg"]
            wg = axes["wg"]
            bhw, c, h, w = tensor.shape
            b = bhw // (hg * wg)
            return (
                tensor.reshape(b, hg, wg, c, h, w)
                .permute(0, 3, 1, 4, 2, 5)
                .contiguous()
                .reshape(b, c, hg * h, wg * w)
            )
        msg = f"Unsupported einops pattern in test shim: {pattern!r}"
        raise NotImplementedError(msg)

    mod = types.ModuleType("einops")
    mod.rearrange = rearrange  # type: ignore[attr-defined]
    sys.modules["einops"] = mod


def kornia_reference_laplacian(
    x: torch.Tensor,
    kernel_size: int = 5,
    border_type: str = "reflect",
    normalized: bool = True,
) -> torch.Tensor:
    """Exact Kornia ``laplacian(x, kernel_size, border_type='reflect', normalized=True)``.

    Constructs the ``kernel_size x kernel_size`` stencil with ``+1`` off-center entries
    and ``1 - kernel_size**2`` at the center, divides by L1 norm when ``normalized=True``,
    and applies depthwise ``F.conv2d`` after reflect padding.
    """
    if kernel_size < 3 or kernel_size % 2 == 0:
        msg = f"kernel_size must be an odd integer >= 3, got {kernel_size}."
        raise ValueError(msg)
    kernel = torch.ones((kernel_size, kernel_size), dtype=x.dtype, device=x.device)
    mid = kernel_size // 2
    kernel[mid, mid] = 1.0 - float(kernel_size * kernel_size)
    if normalized:
        kernel = kernel / kernel.abs().sum()
    channels = x.shape[1]
    weight = (
        kernel.view(1, 1, kernel_size, kernel_size)
        .expand(channels, 1, kernel_size, kernel_size)
        .contiguous()
    )
    pad = kernel_size // 2
    x_pad = torch_f.pad(x, (pad, pad, pad, pad), mode=border_type)
    return torch_f.conv2d(x_pad, weight, groups=channels)


def _install_kornia_shim_if_missing() -> None:
    """Register a minimal ``kornia.filters.laplacian`` shim only if ``kornia`` is absent."""
    if "kornia" in sys.modules or importlib.util.find_spec("kornia") is not None:
        return

    kornia_mod = types.ModuleType("kornia")
    filters_mod = types.ModuleType("kornia.filters")
    filters_mod.laplacian = kornia_reference_laplacian  # type: ignore[attr-defined]
    kornia_mod.filters = filters_mod  # type: ignore[attr-defined]
    sys.modules["kornia"] = kornia_mod
    sys.modules["kornia.filters"] = filters_mod


def ensure_upstream_importable() -> Path:
    """Add ``_references/BiRefNet`` to ``sys.path`` and install optional shims if needed."""
    if not UPSTREAM_ROOT.is_dir():
        msg = f"Upstream reference checkout not found at {UPSTREAM_ROOT}"
        raise FileNotFoundError(msg)
    upstream_str = str(UPSTREAM_ROOT)
    if upstream_str not in sys.path:
        sys.path.insert(0, upstream_str)
    _install_einops_shim_if_missing()
    _install_kornia_shim_if_missing()
    return UPSTREAM_ROOT


_BASE_LATERAL_CHANNELS: dict[str, list[int]] = {
    "vgg16": [512, 512, 256, 128],
    "vgg16bn": [512, 512, 256, 128],
    "resnet50": [2048, 1024, 512, 256],
    "swin_v1_l": [1536, 768, 384, 192],
    "swin_v1_b": [1024, 512, 256, 128],
    "swin_v1_s": [768, 384, 192, 96],
    "swin_v1_t": [768, 384, 192, 96],
    "pvt_v2_b5": [512, 320, 128, 64],
    "pvt_v2_b2": [512, 320, 128, 64],
    "pvt_v2_b1": [512, 320, 128, 64],
    "pvt_v2_b0": [256, 160, 64, 32],
}

_MODULE_CONFIG_TARGETS = (
    "models.modules.aspp",
    "models.modules.decoder_blocks",
    "models.backbones.swin_v1",
    "models.backbones.pvt_v2",
    "models.backbones.build_backbone",
)


def _apply_config_overrides(cfg: Any, overrides: dict[str, Any]) -> None:
    """Apply overrides to an upstream ``Config`` instance and recompute derived fields."""
    for key, value in overrides.items():
        setattr(cfg, key, value)

    if any(k in overrides for k in ("bb", "mul_scl_ipt", "cxt_num")):
        if cfg.bb not in _BASE_LATERAL_CHANNELS:
            msg = f"Unsupported upstream backbone override: {cfg.bb!r}"
            raise ValueError(msg)
        channels = list(_BASE_LATERAL_CHANNELS[cfg.bb])
        if cfg.mul_scl_ipt == "cat":
            channels = [c * 2 for c in channels]
        cfg.lateral_channels_in_collection = channels
        cfg.cxt = channels[1:][::-1][-cfg.cxt_num :] if cfg.cxt_num else []
        cfg.freeze_bb = "dino_v3" in cfg.bb

    if "ms_supervision" in overrides and not cfg.ms_supervision:
        cfg.out_ref = False


@contextmanager
def override_upstream_config(**overrides: Any) -> Generator[Any]:
    """Temporarily override upstream ``config.Config`` and module-level config singletons."""
    ensure_upstream_importable()
    cfg_mod = importlib.import_module("config")
    orig_init = cfg_mod.Config.__init__

    def patched_init(self: Any) -> None:
        orig_init(self)
        _apply_config_overrides(self, overrides)

    cfg_mod.Config.__init__ = patched_init
    saved_module_configs: dict[str, tuple[Any, Any]] = {}
    try:
        active_cfg = cfg_mod.Config()
        for mod_name in _MODULE_CONFIG_TARGETS:
            mod: Any = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "config"):
                saved_module_configs[mod_name] = (mod, mod.config)
                mod.config = active_cfg
        yield active_cfg
    finally:
        cfg_mod.Config.__init__ = orig_init
        for mod_name in _MODULE_CONFIG_TARGETS:
            if mod_name in saved_module_configs:
                mod_saved: Any
                mod_saved, old_cfg = saved_module_configs[mod_name]
                mod_saved.config = old_cfg
            else:
                mod_new: Any = sys.modules.get(mod_name)
                if mod_new is not None and hasattr(mod_new, "config"):
                    mod_new.config = cfg_mod.Config()


def import_upstream(module_name: str) -> Any:
    """Import a module from ``_references/BiRefNet`` after ensuring path and shims."""
    ensure_upstream_importable()
    return importlib.import_module(module_name)


def build_upstream_birefnet(
    *,
    bb: str = "swin_v1_t",
    bb_pretrained: bool = False,
    **config_overrides: Any,
) -> nn.Module:
    """Instantiate upstream PyTorch ``BiRefNet`` with cleanly overridden ``Config``."""
    overrides = {"bb": bb, **config_overrides}
    with override_upstream_config(**overrides):
        birefnet_mod = import_upstream("models.birefnet")
        return birefnet_mod.BiRefNet(bb_pretrained=bb_pretrained)


def nchw_to_nhwc(x: np.ndarray) -> np.ndarray:
    """Transpose 4D array from NCHW to NHWC."""
    return np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)))


def nhwc_to_nchw(x: np.ndarray) -> np.ndarray:
    """Transpose 4D array from NHWC to NCHW."""
    return np.ascontiguousarray(np.transpose(x, (0, 3, 1, 2)))


def randomize_bn_and_deform_params(
    module: nn.Module,
    *,
    seed: int = 0,
    offset_std: float = 0.25,
    modulator_std: float = 0.5,
) -> None:
    """Populate non-trivial BatchNorm stats and non-zero deformable conv weights.

    Upstream ``DeformableConv2d`` zero-initializes ``offset_conv`` and ``modulator_conv``,
    and ``BatchNorm2d`` initializes ``weight=1, bias=0, running_mean=0, running_var=1``.
    Randomizing them ensures parity tests exercise actual bilinear offset sampling,
    modulator scaling, and BatchNorm normalization.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, sub in module.named_modules():
            if isinstance(sub, nn.BatchNorm2d):
                if sub.weight is not None:
                    sub.weight.copy_(torch.empty_like(sub.weight).uniform_(0.5, 1.5, generator=gen))
                if sub.bias is not None:
                    sub.bias.copy_(torch.empty_like(sub.bias).uniform_(-0.3, 0.3, generator=gen))
                if sub.running_mean is not None:
                    sub.running_mean.copy_(
                        torch.empty_like(sub.running_mean).uniform_(-0.5, 0.5, generator=gen)
                    )
                if sub.running_var is not None:
                    sub.running_var.copy_(
                        torch.empty_like(sub.running_var).uniform_(0.5, 2.0, generator=gen)
                    )
            elif name.endswith("offset_conv") and isinstance(sub, nn.Conv2d):
                sub.weight.copy_(
                    torch.empty_like(sub.weight).normal_(0.0, offset_std, generator=gen)
                )
                if sub.bias is not None:
                    sub.bias.copy_(
                        torch.empty_like(sub.bias).normal_(0.0, offset_std, generator=gen)
                    )
            elif name.endswith("modulator_conv") and isinstance(sub, nn.Conv2d):
                sub.weight.copy_(
                    torch.empty_like(sub.weight).normal_(0.0, modulator_std, generator=gen)
                )
                if sub.bias is not None:
                    sub.bias.copy_(
                        torch.empty_like(sub.bias).normal_(0.0, modulator_std, generator=gen)
                    )


def torch_state_dict_to_numpy(module: nn.Module) -> dict[str, np.ndarray]:
    """Export a PyTorch module's ``state_dict`` as detached CPU float/int NumPy arrays."""
    return {k: v.detach().cpu().numpy() for k, v in module.state_dict().items()}


class _BackboneHolder(nnx.Module):
    """Minimal holder enabling ``load_birefnet_weights`` on standalone backbones."""

    def __init__(self, bb: nnx.Module) -> None:
        self.bb = bb


class _SubmoduleHolder(nnx.Module):
    """Minimal holder enabling ``load_birefnet_weights`` on standalone decoder/ASPP blocks."""

    def __init__(self, mod: nnx.Module) -> None:
        self.bb = None
        self.mod = mod


def load_torch_backbone_into_nnx(pt_bb: nn.Module, jax_bb: nnx.Module) -> None:
    """Transfer PyTorch backbone weights into a JAX NNX backbone via ``load_birefnet_weights``."""
    prefixed = {f"bb.{k}": v for k, v in torch_state_dict_to_numpy(pt_bb).items()}
    holder = _BackboneHolder(jax_bb)
    load_birefnet_weights(cast("BiRefNet", holder), prefixed, strict=True)


def load_torch_submodule_into_nnx(pt_mod: nn.Module, jax_mod: nnx.Module) -> None:
    """Transfer PyTorch submodule weights into a JAX NNX module via ``load_birefnet_weights``."""
    prefixed = {f"mod.{k}": v for k, v in torch_state_dict_to_numpy(pt_mod).items()}
    holder = _SubmoduleHolder(jax_mod)
    load_birefnet_weights(cast("BiRefNet", holder), prefixed, strict=True)


def disable_stochastic_layers_torch(module: nn.Module) -> None:
    """Disable Dropout and DropPath in a PyTorch module for deterministic train parity."""
    for sub in module.modules():
        sub_any: Any = sub
        if isinstance(sub, nn.Dropout):
            sub.p = 0.0
        elif hasattr(sub, "drop_prob"):
            sub_any.drop_prob = 0.0
        if hasattr(sub, "attn_drop_prob"):
            sub_any.attn_drop_prob = 0.0


def disable_stochastic_layers_nnx(module: nnx.Module) -> None:
    """Disable Dropout and DropPath rates in an NNX module for deterministic train parity."""
    for _, sub in nnx.iter_modules(module):
        if isinstance(sub, (nnx.Dropout, DropPath)):
            sub.rate = 0.0


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Return the maximum absolute element-wise difference between two arrays."""
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))
