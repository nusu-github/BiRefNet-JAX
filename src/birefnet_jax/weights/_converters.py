"""PyTorch / HuggingFace BiRefNet state-dict to Flax NNX weight converters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from birefnet_jax.backbones._pvt_v2 import PVTv2
from birefnet_jax.backbones._swin import SwinTransformer
from birefnet_jax.weights._pytorch_io import flatten_nnx_state_dict

if TYPE_CHECKING:
    from collections.abc import Mapping

    from birefnet_jax.models._birefnet import BiRefNet

_WRAPPER_PREFIXES = ("module.", "_orig_mod.")
_IGNORED_SUFFIXES = (
    ".num_batches_tracked",
    ".relative_position_index",
    ".attn_mask",
)

_RE_SWIN_NORM = re.compile(r"^bb\.norm([0-3])\.(.+)$")
_RE_PVT_PATCH_EMBED = re.compile(r"^bb\.patch_embed([1-4])\.(.+)$")
_RE_PVT_BLOCK = re.compile(r"^bb\.block([1-4])\.(.+)$")
_RE_PVT_NORM = re.compile(r"^bb\.norm([1-4])\.(.+)$")
_RE_CLS_HEAD = re.compile(r"^cls_head\.0\.(.+)$")
_RE_CONV_OUT1 = re.compile(r"^decoder\.conv_out1\.0\.(.+)$")
_RE_GDT_CONVS = re.compile(r"^decoder\.gdt_convs_([2-4])\.([01])\.(.+)$")
_RE_GDT_HEAD = re.compile(r"^decoder\.gdt_convs_(pred|attn)_([2-4])\.0\.(.+)$")
_RE_GLOBAL_AVG_POOL = re.compile(r"^(.+\.global_avg_pool)\.([12])\.(.+)$")


@dataclass(frozen=True, slots=True)
class WeightLoadReport:
    """Summary returned by :func:`load_birefnet_weights`.

    Attributes:
        loaded_count: Number of NNX variables populated from the source state dict.
        missing_keys: Target NNX keys that had no matching entry in ``state_dict``.
        unexpected_keys: Source keys that were neither mapped nor explicitly ignored.
        skipped_keys: Ignored PyTorch-only buffers (e.g. ``num_batches_tracked``).
    """

    loaded_count: int
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    skipped_keys: tuple[str, ...]


def _strip_wrapper_prefixes(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def _map_structural_prefix(pt_key: str, *, is_swin: bool, is_pvt: bool) -> str:
    """Translate PyTorch module path segments to Flax NNX module path segments."""
    key = pt_key

    if is_swin:
        match = _RE_SWIN_NORM.match(key)
        if match is not None:
            key = f"bb.norms.{match.group(1)}.{match.group(2)}"
    elif is_pvt:
        if (match := _RE_PVT_PATCH_EMBED.match(key)) is not None:
            idx = int(match.group(1)) - 1
            key = f"bb.patch_embeds.{idx}.{match.group(2)}"
        elif (match := _RE_PVT_BLOCK.match(key)) is not None:
            idx = int(match.group(1)) - 1
            key = f"bb.blocks.{idx}.{match.group(2)}"
        elif (match := _RE_PVT_NORM.match(key)) is not None:
            idx = int(match.group(1)) - 1
            key = f"bb.norms.{idx}.{match.group(2)}"

    if (match := _RE_CLS_HEAD.match(key)) is not None:
        key = f"cls_head.{match.group(1)}"
    elif (match := _RE_CONV_OUT1.match(key)) is not None:
        key = f"decoder.conv_out1.{match.group(1)}"
    elif (match := _RE_GDT_CONVS.match(key)) is not None:
        sub = "conv" if match.group(2) == "0" else "bn"
        key = f"decoder.gdt_convs_{match.group(1)}.{sub}.{match.group(3)}"
    elif (match := _RE_GDT_HEAD.match(key)) is not None:
        key = f"decoder.gdt_convs_{match.group(1)}_{match.group(2)}.{match.group(3)}"

    if (match := _RE_GLOBAL_AVG_POOL.match(key)) is not None:
        sub = "conv" if match.group(2) == "1" else "bn"
        key = f"{match.group(1)}.{sub}.{match.group(3)}"

    return key


def _convert_leaf(
    mapped_key: str,
    array: np.ndarray,
    target_vars: Mapping[str, Any],
) -> tuple[str, np.ndarray] | None:
    """Resolve leaf parameter name and apply PyTorch -> JAX axis permutation."""
    if mapped_key in target_vars:
        return mapped_key, array

    if "." not in mapped_key:
        return None
    prefix, leaf = mapped_key.rsplit(".", 1)

    if leaf == "running_mean":
        cand = f"{prefix}.mean"
        return (cand, array) if cand in target_vars else None
    if leaf == "running_var":
        cand = f"{prefix}.var"
        return (cand, array) if cand in target_vars else None
    if leaf == "weight":
        scale_key = f"{prefix}.scale"
        if scale_key in target_vars:
            return scale_key, array
        kernel_key = f"{prefix}.kernel"
        if kernel_key in target_vars:
            if array.ndim == 4:
                # PyTorch Conv2d (O, I, kH, kW) -> Flax Conv (kH, kW, I, O)
                return kernel_key, np.transpose(array, (2, 3, 1, 0))
            if array.ndim == 2:
                # PyTorch Linear (O, I) -> Flax Linear (I, O)
                return kernel_key, np.transpose(array, (1, 0))
            return kernel_key, array

    return None


def load_birefnet_weights(
    model: BiRefNet,
    state_dict: Mapping[str, np.ndarray | jax.Array],
    *,
    strict: bool = True,
) -> WeightLoadReport:
    """Load a PyTorch / HuggingFace BiRefNet state dict into a Flax NNX :class:`BiRefNet`.

    Automatically handles:
    - ``module.`` / ``_orig_mod.`` DDP and ``torch.compile`` prefixes.
    - Ignoring PyTorch-only buffers (``num_batches_tracked``, ``relative_position_index``,
      ``attn_mask``).
    - ``Conv2d`` ``(O, I, kH, kW) -> (kH, kW, I, O)`` and ``Linear`` ``(O, I) -> (I, O)``
      axis transposes.
    - ``BatchNorm`` ``running_mean/running_var -> mean/var`` and ``weight -> scale``.
    - Casting loaded tensors (e.g. FP16 HuggingFace checkpoints) to target NNX parameter dtypes.

    Args:
        model: Target :class:`BiRefNet` instance updated in-place.
        state_dict: Mapping of PyTorch tensor names to NumPy or JAX arrays.
        strict: If ``True``, raise ``ValueError`` when any target parameter is missing
            or any non-ignored source key is unmapped.

    Returns:
        :class:`WeightLoadReport` summarizing loaded, missing, unexpected, and skipped keys.

    Raises:
        ValueError: On tensor shape mismatch, duplicate target mapping, or strict key mismatch.
    """
    target_vars = flatten_nnx_state_dict(model)
    is_swin = isinstance(model.bb, SwinTransformer)
    is_pvt = isinstance(model.bb, PVTv2)

    loaded_targets: set[str] = set()
    unexpected_keys: list[str] = []
    skipped_keys: list[str] = []
    pending_host: dict[str, np.ndarray] = {}

    for raw_key, raw_tensor in state_dict.items():
        clean_key = _strip_wrapper_prefixes(raw_key)
        if clean_key.endswith(_IGNORED_SUFFIXES):
            skipped_keys.append(raw_key)
            continue

        mapped_key = _map_structural_prefix(clean_key, is_swin=is_swin, is_pvt=is_pvt)
        arr = np.asarray(raw_tensor)
        resolved = _convert_leaf(mapped_key, arr, target_vars)
        if resolved is None:
            unexpected_keys.append(raw_key)
            continue

        nnx_key, converted = resolved
        if nnx_key in loaded_targets:
            msg = f"Duplicate mapping to target NNX key '{nnx_key}' from source key '{raw_key}'."
            raise ValueError(msg)

        target_var = target_vars[nnx_key]
        expected_shape = tuple(target_var[...].shape)
        if tuple(converted.shape) != expected_shape:
            msg = (
                f"Shape mismatch loading '{raw_key}' -> '{nnx_key}': "
                f"expected {expected_shape}, got {tuple(converted.shape)}."
            )
            raise ValueError(msg)

        pending_host[nnx_key] = converted
        loaded_targets.add(nnx_key)

    missing_keys = sorted(set(target_vars.keys()) - loaded_targets)
    unexpected_sorted = sorted(unexpected_keys)

    if strict and (missing_keys or unexpected_sorted):
        msg = (
            f"Strict BiRefNet weight load failed: "
            f"{len(missing_keys)} missing keys ({missing_keys[:5]}), "
            f"{len(unexpected_sorted)} unexpected keys ({unexpected_sorted[:5]})."
        )
        raise ValueError(msg)

    # Stream host arrays into NNX variables one tensor at a time so accelerator HBM
    # never holds two complete copies of 220M+ parameters simultaneously.
    for nnx_key, host_arr in pending_host.items():
        target_var = target_vars[nnx_key]
        target_var[...] = jnp.asarray(host_arr, dtype=target_var[...].dtype)

    return WeightLoadReport(
        loaded_count=len(pending_host),
        missing_keys=tuple(missing_keys),
        unexpected_keys=tuple(unexpected_sorted),
        skipped_keys=tuple(sorted(skipped_keys)),
    )
