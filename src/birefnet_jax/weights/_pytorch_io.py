"""Safetensors and restricted PyTorch checkpoint I/O with zero ``torch`` dependency."""

from __future__ import annotations

import collections
import io
import os
import pickle
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from safetensors import safe_open
from safetensors.flax import save_file as save_flax_safetensors
from safetensors.numpy import save_file as save_numpy_safetensors


@dataclass(frozen=True, slots=True)
class _StorageDescriptor:
    dtype_name: str
    np_dtype: np.dtype[Any]
    itemsize: int
    is_bfloat16: bool = False


_TORCH_STORAGE_TYPES: dict[str, _StorageDescriptor] = {
    "FloatStorage": _StorageDescriptor("float32", np.dtype("<f4"), 4),
    "DoubleStorage": _StorageDescriptor("float64", np.dtype("<f8"), 8),
    "HalfStorage": _StorageDescriptor("float16", np.dtype("<f2"), 2),
    "BFloat16Storage": _StorageDescriptor("bfloat16", np.dtype("<u2"), 2, is_bfloat16=True),
    "LongStorage": _StorageDescriptor("int64", np.dtype("<i8"), 8),
    "IntStorage": _StorageDescriptor("int32", np.dtype("<i4"), 4),
    "ShortStorage": _StorageDescriptor("int16", np.dtype("<i2"), 2),
    "CharStorage": _StorageDescriptor("int8", np.dtype("<i1"), 1),
    "ByteStorage": _StorageDescriptor("uint8", np.dtype("<u1"), 1),
    "BoolStorage": _StorageDescriptor("bool", np.dtype("?"), 1),
}


@dataclass(slots=True)
class _RawStorage:
    data: np.ndarray
    is_bfloat16: bool = False


def _bfloat16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert raw IEEE bfloat16 uint16 bit-patterns into float32 numpy arrays."""
    u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _rebuild_tensor(
    storage: _RawStorage,
    storage_offset: int,
    size: tuple[int, ...] | list[int],
    stride: tuple[int, ...] | list[int],
    *_extra: Any,
) -> np.ndarray:
    """Reconstruct a contiguous NumPy array from a PyTorch storage + offset/size/stride."""
    shape = tuple(size)
    strides_elems = tuple(stride)
    offset = storage_offset

    if len(shape) != len(strides_elems):
        msg = f"Mismatched tensor shape {shape} and stride {strides_elems}."
        raise ValueError(msg)

    raw = storage.data
    if any(d < 0 for d in shape):
        msg = f"Negative dimension in tensor shape {shape}."
        raise ValueError(msg)

    if 0 in shape:
        out_dtype = np.float32 if storage.is_bfloat16 else raw.dtype
        return np.empty(shape, dtype=out_dtype)

    # Validate bounds before strided indexing.
    min_idx = offset
    max_idx = offset
    for dim, st in zip(shape, strides_elems, strict=True):
        span = (dim - 1) * st
        if span >= 0:
            max_idx += span
        else:
            min_idx += span
    if min_idx < 0 or max_idx >= raw.size:
        msg = (
            f"Tensor view (offset={offset}, shape={shape}, stride={strides_elems}) "
            f"exceeds storage length {raw.size}."
        )
        raise ValueError(msg)

    itemsize = raw.strides[0]
    byte_strides = tuple(st * itemsize for st in strides_elems)
    view = np.lib.stride_tricks.as_strided(
        raw[offset:],
        shape=shape,
        strides=byte_strides,
        writeable=False,
    )
    arr = np.array(view, copy=True, order="C")
    if storage.is_bfloat16:
        return _bfloat16_u16_to_f32(arr)
    return arr


def _rebuild_parameter(data: np.ndarray, *_extra: Any) -> np.ndarray:
    return data


def _build_storage_class(name: str) -> type:
    return type(name, (), {"_storage_name": name})


_SAFE_STORAGE_CLASSES: dict[str, type] = {
    name: _build_storage_class(name) for name in _TORCH_STORAGE_TYPES
}


class _RestrictedTorchUnpickler(pickle.Unpickler):
    """Restricted unpickler permitting only PyTorch tensor/storage reconstructors."""

    def __init__(self, file_obj: io.BytesIO, zf: zipfile.ZipFile, data_prefix: str) -> None:
        super().__init__(file_obj)
        self._zf = zf
        self._data_prefix = data_prefix
        self._storage_cache: dict[tuple[str, str], _RawStorage] = {}

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "builtins" and name in {"dict", "list", "tuple", "set", "frozenset", "slice"}:
            return (
                getattr(__builtins__, name)
                if not isinstance(__builtins__, dict)
                else __builtins__[name]
            )
        if module == "torch._utils" and name in {"_rebuild_tensor_v2", "_rebuild_tensor"}:
            return _rebuild_tensor
        if module == "torch._utils" and name in {
            "_rebuild_parameter",
            "_rebuild_parameter_with_state",
        }:
            return _rebuild_parameter
        if module in {"torch", "torch.storage"} and name in _SAFE_STORAGE_CLASSES:
            return _SAFE_STORAGE_CLASSES[name]
        msg = f"Disallowed pickle global '{module}.{name}' in PyTorch checkpoint."
        raise pickle.UnpicklingError(msg)

    def persistent_load(self, pid: Any) -> _RawStorage:
        if not (isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage"):
            msg = f"Unsupported persistent_load reference: {pid!r}"
            raise pickle.UnpicklingError(msg)
        storage_cls = pid[1]
        key = str(pid[2])
        numel = int(pid[4])
        storage_name = getattr(storage_cls, "_storage_name", None)
        if storage_name not in _TORCH_STORAGE_TYPES:
            msg = f"Unsupported PyTorch storage type: {storage_cls!r}"
            raise pickle.UnpicklingError(msg)

        cache_key = (storage_name, key)
        if cache_key in self._storage_cache:
            return self._storage_cache[cache_key]

        desc = _TORCH_STORAGE_TYPES[storage_name]
        member_name = f"{self._data_prefix}data/{key}"
        raw_bytes = self._zf.read(member_name)
        expected_bytes = numel * desc.itemsize
        if len(raw_bytes) < expected_bytes:
            msg = (
                f"Storage '{member_name}' truncated: expected at least "
                f"{expected_bytes} bytes, found {len(raw_bytes)}."
            )
            raise ValueError(msg)
        arr = np.frombuffer(raw_bytes, dtype=desc.np_dtype, count=numel)
        storage = _RawStorage(data=arr, is_bfloat16=desc.is_bfloat16)
        self._storage_cache[cache_key] = storage
        return storage


def _unwrap_state_dict(obj: Any) -> dict[str, np.ndarray]:
    """Extract a flat ``{name: np.ndarray}`` mapping from a decoded checkpoint object."""
    if not isinstance(obj, dict):
        msg = f"Expected checkpoint top-level dict, got {type(obj).__name__}."
        raise ValueError(msg)

    for wrapper_key in ("state_dict", "model", "model_state_dict"):
        candidate = obj.get(wrapper_key)
        if (
            isinstance(candidate, dict)
            and candidate
            and all(isinstance(v, np.ndarray) for v in candidate.values())
        ):
            return {str(k): v for k, v in candidate.items()}

    tensors = {str(k): v for k, v in obj.items() if isinstance(v, np.ndarray)}
    if not tensors:
        msg = "Checkpoint dictionary does not contain any tensor arrays."
        raise ValueError(msg)
    return tensors


def load_pytorch_state_dict(path: str | Path) -> dict[str, np.ndarray]:
    """Load a PyTorch ZIP checkpoint (``.pth`` / ``.pt``) into NumPy arrays without ``torch``.

    Uses a restricted ``pickle.Unpickler`` that only permits PyTorch tensor/storage
    reconstructors and standard container types, rejecting arbitrary code execution.
    ``BFloat16Storage`` tensors are decoded losslessly into ``float32`` arrays.

    Args:
        path: Path to a PyTorch ZIP checkpoint file.

    Returns:
        Dictionary mapping parameter/buffer names to contiguous ``np.ndarray`` tensors.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is not a valid PyTorch ZIP archive or lacks ``data.pkl``.
        pickle.UnpicklingError: If the pickle stream references disallowed globals.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        msg = f"PyTorch checkpoint not found: {ckpt_path}"
        raise FileNotFoundError(msg)
    if not zipfile.is_zipfile(ckpt_path):
        msg = f"Expected a PyTorch ZIP checkpoint archive, got non-zip file: {ckpt_path}"
        raise ValueError(msg)

    with zipfile.ZipFile(ckpt_path, mode="r") as zf:
        pkl_candidates = [name for name in zf.namelist() if name.endswith("data.pkl")]
        if not pkl_candidates:
            msg = f"Archive '{ckpt_path}' does not contain a PyTorch 'data.pkl' entry."
            raise ValueError(msg)
        pkl_name = pkl_candidates[0]
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)
        unpickler = _RestrictedTorchUnpickler(io.BytesIO(pkl_bytes), zf, prefix)
        decoded = unpickler.load()

    return _unwrap_state_dict(decoded)


def load_safetensors_state_dict(path: str | Path) -> dict[str, np.ndarray]:
    """Load a ``.safetensors`` file into CPU NumPy arrays.

    ``BF16`` tensors (which NumPy does not represent natively) are decoded via
    ``safetensors`` Flax loader and returned as ``float32`` NumPy arrays.

    Args:
        path: Path to the ``.safetensors`` file.

    Returns:
        Dictionary mapping tensor names to ``np.ndarray`` values.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    sf_path = Path(path)
    if not sf_path.is_file():
        msg = f"Safetensors file not found: {sf_path}"
        raise FileNotFoundError(msg)

    result: dict[str, np.ndarray] = {}
    bf16_keys: list[str] = []

    with safe_open(str(sf_path), framework="numpy") as handle:
        for key in handle.keys():  # noqa: SIM118
            try:
                result[key] = np.asarray(handle.get_tensor(key))
            except TypeError:
                bf16_keys.append(key)

    if bf16_keys:
        with safe_open(str(sf_path), framework="flax") as handle:
            for key in bf16_keys:
                arr = handle.get_tensor(key)
                result[key] = np.asarray(arr.astype(jnp.float32))

    return result


def flatten_nnx_state_dict(model: nnx.Module) -> dict[str, nnx.Variable[Any]]:
    """Return a dotted-path mapping of all ``Param`` and ``BatchStat`` variables in ``model``."""
    state = nnx.state(model, (nnx.Param, nnx.BatchStat))
    flat: dict[str, nnx.Variable[Any]] = {}
    for path, var in nnx.to_flat_state(state):
        key = ".".join(str(part) for part in path)
        flat[key] = var
    return flat


def save_nnx_safetensors(
    model: nnx.Module,
    path: str | Path,
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Atomically serialize a Flax NNX model's ``Param`` and ``BatchStat`` state to safetensors.

    Args:
        model: Flax NNX module to save.
        path: Destination ``.safetensors`` path (parent directories created if needed).
        metadata: Optional string metadata dictionary stored in the safetensors header.

    Returns:
        Resolved destination :class:`pathlib.Path`.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    flat_vars = flatten_nnx_state_dict(model)

    has_bf16 = any(var[...].dtype == jnp.bfloat16 for var in flat_vars.values())
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_", suffix=".safetensors")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if has_bf16:
            tensors_jax: dict[str, jax.Array] = {
                k: jnp.asarray(v[...]) for k, v in flat_vars.items()
            }
            save_flax_safetensors(tensors_jax, str(tmp_path), metadata=metadata)
        else:
            tensors_np: dict[str, np.ndarray] = {
                k: np.asarray(v[...]) for k, v in flat_vars.items()
            }
            save_numpy_safetensors(tensors_np, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def load_nnx_safetensors(
    model: nnx.Module,
    path: str | Path,
    *,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load NNX-native safetensors weights produced by :func:`save_nnx_safetensors` into ``model``.

    Args:
        model: Target Flax NNX module updated in-place.
        path: Path to an NNX ``.safetensors`` file.
        strict: If ``True``, raise ``ValueError`` on any missing or unexpected keys.

    Returns:
        Tuple ``(missing_keys, unexpected_keys)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: On shape mismatch, or when ``strict=True`` and keys do not match exactly.
    """
    sf_path = Path(path)
    if not sf_path.is_file():
        msg = f"Safetensors file not found: {sf_path}"
        raise FileNotFoundError(msg)

    loaded = load_safetensors_state_dict(sf_path)
    target_vars = flatten_nnx_state_dict(model)

    missing_keys: list[str] = []
    unexpected_keys = sorted(set(loaded.keys()) - set(target_vars.keys()))

    for key, var in target_vars.items():
        if key not in loaded:
            missing_keys.append(key)
            continue
        arr = loaded[key]
        expected_shape = tuple(var[...].shape)
        if tuple(arr.shape) != expected_shape:
            msg = (
                f"Shape mismatch for NNX key '{key}': "
                f"expected {expected_shape}, got {tuple(arr.shape)}."
            )
            raise ValueError(msg)
        var[...] = jnp.asarray(arr, dtype=var[...].dtype)

    if strict and (missing_keys or unexpected_keys):
        msg = (
            f"Strict NNX safetensors load failed: "
            f"{len(missing_keys)} missing keys ({missing_keys[:5]}), "
            f"{len(unexpected_keys)} unexpected keys ({unexpected_keys[:5]})."
        )
        raise ValueError(msg)

    return missing_keys, unexpected_keys
