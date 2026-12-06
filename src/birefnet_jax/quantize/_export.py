"""StableHLO serialization and raw PJRT AOT bundle export for BiRefNet models."""

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
from flax import nnx

from birefnet_jax.models import BiRefNet, BiRefNetOutput

_PJRT_IFRT_TAG = b"pjrt_ifrt"


@dataclass(frozen=True, slots=True)
class PjrtBundleMetadata:
    """Metadata describing a self-contained AOT-compiled raw PJRT executable bundle."""

    model_name: str
    platform: str
    device_kind: str
    input_shape: tuple[int, int, int, int]
    input_dtype: str
    output_shape: tuple[int, int, int, int]
    output_dtype: str
    executable_filename: str = "executable.pjrt"
    executable_bytes: int = 0
    const_args: int = 0
    stripped_ifrt_header_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        data = asdict(self)
        data["input_shape"] = list(self.input_shape)
        data["output_shape"] = list(self.output_shape)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PjrtBundleMetadata":
        """Reconstruct :class:`PjrtBundleMetadata` from a decoded JSON dictionary."""
        in_shape = tuple(int(v) for v in data["input_shape"])
        out_shape = tuple(int(v) for v in data["output_shape"])
        if len(in_shape) != 4 or len(out_shape) != 4:
            msg = f"Expected 4D input/output shapes, got {in_shape} and {out_shape}."
            raise ValueError(msg)
        return cls(
            model_name=str(data["model_name"]),
            platform=str(data["platform"]),
            device_kind=str(data["device_kind"]),
            input_shape=(in_shape[0], in_shape[1], in_shape[2], in_shape[3]),
            input_dtype=str(data["input_dtype"]),
            output_shape=(out_shape[0], out_shape[1], out_shape[2], out_shape[3]),
            output_dtype=str(data["output_dtype"]),
            executable_filename=str(data.get("executable_filename", "executable.pjrt")),
            executable_bytes=int(data.get("executable_bytes", 0)),
            const_args=int(data.get("const_args", 0)),
            stripped_ifrt_header_bytes=int(data.get("stripped_ifrt_header_bytes", 0)),
        )


def _infer_model_dtype(model: nnx.Module, dtype: jnp.dtype | None) -> jnp.dtype:
    if dtype is not None:
        return jnp.dtype(dtype)
    if isinstance(model, BiRefNet):
        return model.config.precision.to_dtype()
    return jnp.dtype(jnp.float32)


def _freeze_leaf_to_host(leaf: Any) -> Any:
    """Convert numeric JAX arrays to NumPy constants while leaving PRNGKey leaves untouched."""
    if isinstance(leaf, jax.Array) and not jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        return np.asarray(leaf)
    return leaf


def _make_closed_over_infer_fn(model: nnx.Module) -> jax.stages.Wrapped:
    """Create a pure ``jax.jit`` function embedding all model parameters as HLO constants."""
    graphdef, state = nnx.split(model)
    # Capture numeric leaves as host NumPy arrays and lift them via ``jnp.asarray`` inside ``jit``
    # so XLA embeds weights as HLO constants (const_args == 0) while keeping every module leaf a
    # JAX array during tracing (e.g., for JAX-indexed gather tables).
    np_state = jax.tree.map(_freeze_leaf_to_host, state)
    is_birefnet = isinstance(model, BiRefNet)

    def infer(x: jax.Array) -> jax.Array:
        jax_state = jax.tree.map(
            lambda leaf: jnp.asarray(leaf) if isinstance(leaf, np.ndarray) else leaf,
            np_state,
        )
        merged = nnx.merge(graphdef, jax_state)
        out = merged(x, train=False) if is_birefnet else merged(x)
        if isinstance(out, BiRefNetOutput):
            return out.preds[-1]
        return out

    return jax.jit(infer)


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _strip_ifrt_executable_header(raw: bytes) -> tuple[bytes, int]:
    """Strip JAX's leading varint-delimited ``SerializedXlaExecutableMetadata`` envelope.

    JAX's ``runtime_executable().serialize()`` prepends a length-delimited protobuf header
    identifying ``pjrt_ifrt`` before the raw PJRT serialized executable payload. Removing this
    envelope yields raw bytes accepted directly by ``PJRT_Client_DeserializeAndLoad``.

    Returns:
        Tuple ``(raw_pjrt_bytes, stripped_byte_count)``.
    """
    pos = 0
    shift = 0
    header_len = 0
    max_varint_bytes = min(10, len(raw))
    while pos < max_varint_bytes:
        byte = raw[pos]
        pos += 1
        header_len |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            break
        shift += 7
    else:
        return raw, 0

    end = pos + header_len
    if header_len <= 0 or end >= len(raw):
        return raw, 0

    header = raw[pos:end]
    if _PJRT_IFRT_TAG in header:
        return raw[end:], end
    return raw, 0


def export_stablehlo(
    model: nnx.Module,
    *,
    height: int = 1024,
    width: int = 1024,
    batch_size: int = 1,
    dtype: jnp.dtype | None = None,
    platforms: Sequence[str] = ("cpu", "cuda"),
) -> jax.export.Exported:
    """Export an NNX model to a multi-platform StableHLO :class:`jax.export.Exported` artifact.

    Args:
        model: Flax NNX model (e.g., :class:`BiRefNet`).
        height: Static input image height.
        width: Static input image width.
        batch_size: Static batch size (default ``1``).
        dtype: Optional input dtype override (defaults to ``model.config.precision`` or float32).
        platforms: Target XLA lowering platforms (default ``("cpu", "cuda")``).

    Returns:
        Serialized-ready :class:`jax.export.Exported` object with weights embedded as constants.
    """
    if height <= 0 or width <= 0 or batch_size <= 0:
        msg = f"batch_size, height, width must be positive, got ({batch_size}, {height}, {width})."
        raise ValueError(msg)

    resolved_dtype = _infer_model_dtype(model, dtype)
    infer_fn = _make_closed_over_infer_fn(model)
    input_spec = jax.ShapeDtypeStruct((batch_size, height, width, 3), resolved_dtype)
    return jax.export.export(infer_fn, platforms=tuple(platforms))(input_spec)


def save_exported(exported: jax.export.Exported, path: str | Path) -> Path:
    """Serialize a :class:`jax.export.Exported` artifact to disk via FlatBuffers atomically.

    Args:
        exported: Exported StableHLO object produced by :func:`export_stablehlo`.
        path: Destination file path (e.g., ``model.stablehlo``).

    Returns:
        Resolved path to the saved binary artifact.
    """
    resolved = Path(path)
    return _atomic_write_bytes(resolved, bytes(exported.serialize()))


def load_exported(path: str | Path) -> jax.export.Exported:
    """Load a FlatBuffers-serialized :class:`jax.export.Exported` artifact from disk.

    Args:
        path: Path to an exported artifact created by :func:`save_exported`.

    Returns:
        Deserialized :class:`jax.export.Exported` callable via ``.call(...)``.
    """
    resolved = Path(path)
    if not resolved.is_file():
        msg = f"Exported artifact not found: {resolved}"
        raise FileNotFoundError(msg)
    return jax.export.deserialize(bytearray(resolved.read_bytes()))


def export_pjrt_bundle(
    model: nnx.Module,
    output_dir: str | Path,
    *,
    height: int = 1024,
    width: int = 1024,
    batch_size: int = 1,
    dtype: jnp.dtype | None = None,
    model_name: str = "custom",
) -> PjrtBundleMetadata:
    """Compile an NNX model into a self-contained raw PJRT AOT bundle.

    All model weights are embedded as HLO constants (``const_args == 0``), and JAX's leading
    varint-delimited ``pjrt_ifrt`` metadata header is stripped so ``executable.pjrt`` holds raw
    PJRT bytes loadable directly by ``PJRT_Client_DeserializeAndLoad``. Writes
    ``executable.pjrt`` and ``metadata.json`` atomically into ``output_dir``.

    Args:
        model: Flax NNX model to compile.
        output_dir: Directory where ``executable.pjrt`` and ``metadata.json`` are written.
        height: Static input height.
        width: Static input width.
        batch_size: Static batch size (default ``1``).
        dtype: Optional input dtype override.
        model_name: Logical model identifier recorded in ``metadata.json``.

    Returns:
        :class:`PjrtBundleMetadata` describing the exported bundle.
    """
    if height <= 0 or width <= 0 or batch_size <= 0:
        msg = f"batch_size, height, width must be positive, got ({batch_size}, {height}, {width})."
        raise ValueError(msg)

    resolved_dtype = _infer_model_dtype(model, dtype)
    infer_fn = _make_closed_over_infer_fn(model)
    input_spec = jax.ShapeDtypeStruct((batch_size, height, width, 3), resolved_dtype)

    # Export through StableHLO for the active platform so XLA embeds all closed-over model weights
    # inline as HLO constants (const_args == 0) instead of hoisting them as runtime arguments.
    exported = jax.export.export(
        infer_fn,
        platforms=(jax.export.default_export_platform(),),
    )(input_spec)
    lowered = jax.jit(exported.call).lower(input_spec)
    compiled = lowered.compile()

    const_args = getattr(getattr(compiled, "_params", None), "const_args", ())
    const_args_count = len(const_args)
    if const_args_count != 0:
        msg = (
            f"Expected all model weights to be embedded as HLO constants (const_args == 0), "
            f"but compiled executable retained {const_args_count} external constant args."
        )
        raise RuntimeError(msg)

    runtime_exec = compiled.runtime_executable()
    if runtime_exec is None:
        msg = "Compiled executable does not expose a serializable PJRT runtime executable."
        raise RuntimeError(msg)
    raw_serialized = bytes(runtime_exec.serialize())
    pjrt_bytes, stripped_bytes = _strip_ifrt_executable_header(raw_serialized)

    out_aval = lowered.out_info
    out_shape_raw = tuple(int(d) for d in out_aval.shape)
    if len(out_shape_raw) != 4:
        msg = f"Expected 4D NHWC output tensor, got shape {out_shape_raw}."
        raise ValueError(msg)

    device = jax.devices()[0]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exec_filename = "executable.pjrt"
    _atomic_write_bytes(out_dir / exec_filename, pjrt_bytes)

    metadata = PjrtBundleMetadata(
        model_name=model_name,
        platform=device.platform,
        device_kind=device.device_kind,
        input_shape=(batch_size, height, width, 3),
        input_dtype=str(resolved_dtype),
        output_shape=(out_shape_raw[0], out_shape_raw[1], out_shape_raw[2], out_shape_raw[3]),
        output_dtype=str(jnp.dtype(out_aval.dtype)),
        executable_filename=exec_filename,
        executable_bytes=len(pjrt_bytes),
        const_args=const_args_count,
        stripped_ifrt_header_bytes=stripped_bytes,
    )
    meta_json = json.dumps(metadata.to_dict(), indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(out_dir / "metadata.json", meta_json)
    return metadata
