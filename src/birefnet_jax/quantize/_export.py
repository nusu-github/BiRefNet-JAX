"""StableHLO serialization, Orbax serving bundles, and raw PJRT AOT export for BiRefNet models."""

import importlib.metadata
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint.experimental.v1 as ocp_v1
import qwix
from flax import nnx
from qwix._src.providers import boxed_param

from birefnet_jax.models import BiRefNet, BiRefNetOutput

_PJRT_IFRT_TAG = b"pjrt_ifrt"
_DEFAULT_EXPORT_PLATFORMS: tuple[str, ...] = ("cpu", "cuda", "tpu")
_NNX_STATE_SERIALIZED_NAME = "flax.nnx.State"
_NNX_STATE_REGISTERED = False


def _jaxlib_version() -> str:
    """Return the installed ``jaxlib`` distribution version."""
    try:
        return importlib.metadata.version("jaxlib")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _ensure_nnx_state_export_registered() -> None:
    """Register ``flax.nnx.State`` for ``jax.export`` FlatBuffers serialization once."""
    global _NNX_STATE_REGISTERED
    if _NNX_STATE_REGISTERED:
        return
    try:
        jax.export.register_pytree_node_serialization(
            nnx.State,
            serialized_name=_NNX_STATE_SERIALIZED_NAME,
            serialize_auxdata=lambda keys: json.dumps([str(k) for k in keys]).encode("utf-8"),
            deserialize_auxdata=lambda raw: tuple(json.loads(raw.decode("utf-8"))),
        )
    except ValueError as exc:
        # Already registered in this process (e.g., module reload).
        if _NNX_STATE_SERIALIZED_NAME not in str(exc):
            raise
    _NNX_STATE_REGISTERED = True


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
    jax_version: str = ""
    jaxlib_version: str = ""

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
            jax_version=str(data.get("jax_version", "")),
            jaxlib_version=str(data.get("jaxlib_version", "")),
        )


@dataclass(frozen=True, slots=True)
class OrbaxServingMetadata:
    """Metadata describing a stateless StableHLO + Orbax TensorStore serving bundle.

    Weights are persisted separately from the StableHLO computation graph so checkpoints can be
    swapped, averaged, or upgraded without re-exporting HLO.
    """

    model_name: str
    platforms: tuple[str, ...]
    input_shape: tuple[int, int, int, int]
    input_dtype: str
    output_shape: tuple[int, int, int, int]
    output_dtype: str
    jax_version: str
    stablehlo_filename: str = "model.stablehlo"
    weights_dirname: str = "weights"
    stablehlo_bytes: int = 0
    num_weight_tensors: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        data = asdict(self)
        data["platforms"] = list(self.platforms)
        data["input_shape"] = list(self.input_shape)
        data["output_shape"] = list(self.output_shape)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OrbaxServingMetadata":
        """Reconstruct :class:`OrbaxServingMetadata` from a decoded JSON dictionary."""
        in_shape = tuple(int(v) for v in data["input_shape"])
        out_shape = tuple(int(v) for v in data["output_shape"])
        if len(in_shape) != 4 or len(out_shape) != 4:
            msg = f"Expected 4D input/output shapes, got {in_shape} and {out_shape}."
            raise ValueError(msg)
        return cls(
            model_name=str(data["model_name"]),
            platforms=tuple(str(p) for p in data["platforms"]),
            input_shape=(in_shape[0], in_shape[1], in_shape[2], in_shape[3]),
            input_dtype=str(data["input_dtype"]),
            output_shape=(out_shape[0], out_shape[1], out_shape[2], out_shape[3]),
            output_dtype=str(data["output_dtype"]),
            jax_version=str(data.get("jax_version", "")),
            stablehlo_filename=str(data.get("stablehlo_filename", "model.stablehlo")),
            weights_dirname=str(data.get("weights_dirname", "weights")),
            stablehlo_bytes=int(data.get("stablehlo_bytes", 0)),
            num_weight_tensors=int(data.get("num_weight_tensors", 0)),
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


def _pack_subbyte_array_for_storage(arr: jax.Array) -> Any:
    """Pack 4-bit ``int4``/``uint4`` arrays into ``uint8`` bytes for TensorStore persistence."""
    dtype_name = jnp.dtype(arr.dtype).name
    if dtype_name not in {"int4", "uint4"}:
        return arr
    host_u8 = np.asarray(arr).astype(np.uint8) & np.uint8(0x0F)
    flat = host_u8.reshape(-1)
    if flat.size % 2 != 0:
        flat = np.concatenate([flat, np.zeros((1,), dtype=np.uint8)])
    packed = (flat[0::2] | (flat[1::2] << np.uint8(4))).astype(np.uint8)
    return jnp.asarray(packed)


def _unpack_subbyte_array_from_storage(
    packed: jax.Array,
    target_shape: tuple[int, ...],
    target_dtype: jnp.dtype,
) -> jax.Array:
    """Unpack a ``uint8`` byte-packed buffer back into a 4-bit ``int4``/``uint4`` JAX array."""
    low = jnp.bitwise_and(packed, jnp.uint8(0x0F))
    high = jnp.right_shift(packed, jnp.uint8(4))
    interleaved = jnp.stack([low, high], axis=-1).reshape(-1)
    total = int(np.prod(target_shape))
    nibbles = interleaved[:total]
    if jnp.dtype(target_dtype).name == "int4":
        signed = jnp.where(
            nibbles >= jnp.uint8(8),
            nibbles.astype(jnp.int8) - jnp.int8(16),
            nibbles.astype(jnp.int8),
        )
        return signed.astype(target_dtype).reshape(target_shape)
    return nibbles.astype(target_dtype).reshape(target_shape)


def _stringify_tree_keys(node: Any) -> Any:
    """Convert nested dictionary keys to strings and pack 4-bit arrays into ``uint8`` bytes."""
    if isinstance(node, boxed_param.WithAux):
        return {"array": _stringify_tree_keys(node.array)}
    if isinstance(node, qwix.QArray):
        q_dict: dict[str, Any] = {
            "qvalue": _pack_subbyte_array_for_storage(node.qvalue),
            "scale": node.scale,
        }
        if node.zero_point is not None:
            q_dict["zero_point"] = _pack_subbyte_array_for_storage(node.zero_point)
        return q_dict
    if isinstance(node, jax.Array):
        return _pack_subbyte_array_for_storage(node)
    if isinstance(node, dict):
        return {str(k): _stringify_tree_keys(v) for k, v in node.items()}
    return node


def _restore_leaf_array(template_arr: Any, pure_val: Any) -> Any:
    """Restore a template array or ``WithAux``/``QArray`` from its pure serving leaf."""
    if isinstance(template_arr, boxed_param.WithAux) and isinstance(pure_val, Mapping):
        inner = pure_val.get("array", pure_val)
        with_aux_ctor: Any = boxed_param.WithAux
        return with_aux_ctor(_restore_leaf_array(template_arr.array, inner), template_arr.how)
    if isinstance(template_arr, qwix.QArray) and isinstance(pure_val, Mapping):
        qvalue = _restore_leaf_array(template_arr.qvalue, pure_val["qvalue"])
        scale = _restore_leaf_array(template_arr.scale, pure_val["scale"])
        zp = (
            _restore_leaf_array(template_arr.zero_point, pure_val["zero_point"])
            if template_arr.zero_point is not None and "zero_point" in pure_val
            else None
        )
        return replace(template_arr, qvalue=qvalue, scale=scale, zero_point=zp)
    if (
        isinstance(template_arr, jax.Array)
        and isinstance(pure_val, jax.Array)
        and jnp.dtype(template_arr.dtype).name in {"int4", "uint4"}
        and jnp.dtype(pure_val.dtype) == jnp.uint8
    ):
        return _unpack_subbyte_array_from_storage(
            pure_val,
            template_arr.shape,
            template_arr.dtype,
        )
    return pure_val


def extract_serving_state(model: nnx.Module) -> nnx.State:
    """Extract a pure string-keyed :class:`nnx.State` of non-RNG weights for stateless serving.

    The returned :class:`nnx.State` matches the exact input PyTree expected by a stateless
    :class:`jax.export.Exported` graph created by :func:`export_orbax_serving_bundle`, enabling
    zero-re-export weight swapping or interpolation across compatible checkpoints (including
    data-free 4-bit and 8-bit quantized ``QArray`` models).
    """
    _, weights_state, _ = nnx.split(model, nnx.Not(nnx.RngState), nnx.RngState)
    return nnx.State(_stringify_tree_keys(nnx.to_pure_dict(weights_state)))


def _rebuild_nnx_state_from_pure(template: nnx.State, pure_state: nnx.State) -> nnx.State:
    """Populate a template ``nnx.State`` (with ``Variable``/``QArray`` wrappers) from pure dicts."""
    pure_dict = nnx.to_pure_dict(pure_state)
    rebuilt_flat: list[tuple[tuple[Any, ...], Any]] = []
    for path, val in nnx.to_flat_state(template):
        cursor: Any = pure_dict
        for key in path:
            s_key = str(key)
            if isinstance(cursor, Mapping) and s_key in cursor:
                cursor = cursor[s_key]
            else:
                break
        if isinstance(val, nnx.Variable):
            inner_template = val.get_value()
            rebuilt_flat.append(
                (path, val.replace(value=_restore_leaf_array(inner_template, cursor)))
            )
        else:
            rebuilt_flat.append((path, _restore_leaf_array(val, cursor)))
    return nnx.from_flat_state(rebuilt_flat)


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
    platforms: Sequence[str] = _DEFAULT_EXPORT_PLATFORMS,
) -> jax.export.Exported:
    """Export an NNX model to a multi-platform StableHLO :class:`jax.export.Exported` artifact.

    Args:
        model: Flax NNX model (e.g., :class:`BiRefNet`).
        height: Static input image height.
        width: Static input image width.
        batch_size: Static batch size (default ``1``).
        dtype: Optional input dtype override (defaults to ``model.config.precision`` or float32).
        platforms: Target XLA lowering platforms (default ``("cpu", "cuda", "tpu")``).

    Returns:
        Serialization-ready :class:`jax.export.Exported` object with weights embedded as constants.
    """
    if height <= 0 or width <= 0 or batch_size <= 0:
        msg = f"batch_size, height, width must be positive, got ({batch_size}, {height}, {width})."
        raise ValueError(msg)
    platform_tuple = tuple(platforms)
    if not platform_tuple:
        msg = "platforms must contain at least one target platform."
        raise ValueError(msg)

    resolved_dtype = _infer_model_dtype(model, dtype)
    infer_fn = _make_closed_over_infer_fn(model)
    input_spec = jax.ShapeDtypeStruct((batch_size, height, width, 3), resolved_dtype)
    return jax.export.export(infer_fn, platforms=platform_tuple)(input_spec)


def save_exported(exported: jax.export.Exported, path: str | Path) -> Path:
    """Serialize a :class:`jax.export.Exported` artifact to disk via FlatBuffers atomically.

    Args:
        exported: Exported StableHLO object produced by :func:`export_stablehlo`.
        path: Destination file path (e.g., ``model.stablehlo``).

    Returns:
        Resolved path to the saved binary artifact.
    """
    _ensure_nnx_state_export_registered()
    resolved = Path(path)
    return _atomic_write_bytes(resolved, bytes(exported.serialize()))


def load_exported(path: str | Path) -> jax.export.Exported:
    """Load a FlatBuffers-serialized :class:`jax.export.Exported` artifact from disk.

    Args:
        path: Path to an exported artifact created by :func:`save_exported`.

    Returns:
        Deserialized :class:`jax.export.Exported` callable via ``.call(...)``.
    """
    _ensure_nnx_state_export_registered()
    resolved = Path(path)
    if not resolved.is_file():
        msg = f"Exported artifact not found: {resolved}"
        raise FileNotFoundError(msg)
    return jax.export.deserialize(bytearray(resolved.read_bytes()))


def export_orbax_serving_bundle(
    model: nnx.Module,
    output_dir: str | Path,
    *,
    height: int = 1024,
    width: int = 1024,
    batch_size: int = 1,
    dtype: jnp.dtype | None = None,
    platforms: Sequence[str] = _DEFAULT_EXPORT_PLATFORMS,
    model_name: str = "custom",
) -> OrbaxServingMetadata:
    """Export a stateless StableHLO graph + Orbax TensorStore weights serving bundle.

    Separates the pure StableHLO computation graph (``model.stablehlo``, taking
    ``(params_state, x)`` with zero baked-in weight constants) from model parameters stored via
    ``orbax.checkpoint.experimental.v1`` in ``weights/``, alongside ``metadata.json``. Uses only
    public ``jax.export`` and Orbax v1 APIs (no private IFRT internals).

    Args:
        model: Flax NNX model (e.g., :class:`BiRefNet`).
        output_dir: Target directory for ``model.stablehlo``, ``weights/``, and ``metadata.json``.
        height: Static input image height.
        width: Static input image width.
        batch_size: Static batch size (default ``1``).
        dtype: Optional input dtype override.
        platforms: Target XLA lowering platforms (default ``("cpu", "cuda", "tpu")``).
        model_name: Logical model identifier recorded in ``metadata.json``.

    Returns:
        :class:`OrbaxServingMetadata` describing the exported serving bundle.
    """
    if height <= 0 or width <= 0 or batch_size <= 0:
        msg = f"batch_size, height, width must be positive, got ({batch_size}, {height}, {width})."
        raise ValueError(msg)
    platform_tuple = tuple(platforms)
    if not platform_tuple:
        msg = "platforms must contain at least one target platform."
        raise ValueError(msg)

    _ensure_nnx_state_export_registered()
    resolved_dtype = _infer_model_dtype(model, dtype)
    is_birefnet = isinstance(model, BiRefNet)

    graphdef, weights_state, rng_state = nnx.split(model, nnx.Not(nnx.RngState), nnx.RngState)
    str_weights_dict = _stringify_tree_keys(nnx.to_pure_dict(weights_state))
    pure_weights_state = nnx.State(str_weights_dict)

    def infer(params_state: nnx.State, x: jax.Array) -> jax.Array:
        rebuilt_state = _rebuild_nnx_state_from_pure(weights_state, params_state)
        merged = nnx.merge(graphdef, rebuilt_state, rng_state)
        out = merged(x, train=False) if is_birefnet else merged(x)
        if isinstance(out, BiRefNetOutput):
            return out.preds[-1]
        return out

    state_spec = jax.tree.map(
        lambda arr: jax.ShapeDtypeStruct(arr.shape, arr.dtype),
        pure_weights_state,
    )
    input_spec = jax.ShapeDtypeStruct((batch_size, height, width, 3), resolved_dtype)
    exported = jax.export.export(jax.jit(infer), platforms=platform_tuple)(state_spec, input_spec)

    if len(exported.out_avals) != 1:
        msg = f"Expected a single output tensor from serving graph, got {len(exported.out_avals)}."
        raise ValueError(msg)
    out_aval = exported.out_avals[0]
    out_shape_raw = tuple(int(d) for d in out_aval.shape)
    if len(out_shape_raw) != 4:
        msg = f"Expected 4D NHWC output tensor, got shape {out_shape_raw}."
        raise ValueError(msg)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stablehlo_filename = "model.stablehlo"
    weights_dirname = "weights"
    stablehlo_path = save_exported(exported, out_dir / stablehlo_filename)
    ocp_v1.save(str(out_dir / weights_dirname), str_weights_dict, overwrite=True)

    metadata = OrbaxServingMetadata(
        model_name=model_name,
        platforms=platform_tuple,
        input_shape=(batch_size, height, width, 3),
        input_dtype=str(resolved_dtype),
        output_shape=(out_shape_raw[0], out_shape_raw[1], out_shape_raw[2], out_shape_raw[3]),
        output_dtype=str(jnp.dtype(out_aval.dtype)),
        jax_version=jax.__version__,
        stablehlo_filename=stablehlo_filename,
        weights_dirname=weights_dirname,
        stablehlo_bytes=stablehlo_path.stat().st_size,
        num_weight_tensors=len(jax.tree.leaves(pure_weights_state)),
    )
    meta_json = json.dumps(metadata.to_dict(), indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(out_dir / "metadata.json", meta_json)
    return metadata


def load_orbax_serving_bundle(
    bundle_dir: str | Path,
) -> tuple[jax.export.Exported, nnx.State, OrbaxServingMetadata]:
    """Load a stateless StableHLO + Orbax TensorStore serving bundle from disk.

    Reconstructs the abstract parameter PyTree directly from the loaded StableHLO signature so
    Orbax restores tensors onto the active device cleanly across hardware topologies.

    Args:
        bundle_dir: Directory created by :func:`export_orbax_serving_bundle`.

    Returns:
        Tuple ``(exported, weights_state, metadata)`` where ``exported.call(weights_state, x)``
        executes stateless inference.

    Raises:
        FileNotFoundError: If the bundle directory or any required artifact is missing.
    """
    _ensure_nnx_state_export_registered()
    resolved = Path(bundle_dir)
    meta_path = resolved / "metadata.json"
    if not meta_path.is_file():
        msg = f"Orbax serving bundle metadata not found: {meta_path}"
        raise FileNotFoundError(msg)

    metadata = OrbaxServingMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
    stablehlo_path = resolved / metadata.stablehlo_filename
    weights_path = resolved / metadata.weights_dirname
    if not stablehlo_path.is_file():
        msg = f"Orbax serving bundle StableHLO artifact not found: {stablehlo_path}"
        raise FileNotFoundError(msg)
    if not weights_path.exists():
        msg = f"Orbax serving bundle weights directory not found: {weights_path}"
        raise FileNotFoundError(msg)

    exported = load_exported(stablehlo_path)
    target_sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    in_specs = [
        jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=target_sharding)
        for aval in exported.in_avals
    ]
    abstract_args, _ = jax.tree.unflatten(exported.in_tree, in_specs)
    abstract_weights_dict: Any = nnx.to_pure_dict(abstract_args[0])
    loaded_weights_dict = cast(
        "Mapping[str, Any]",
        ocp_v1.load(str(weights_path), abstract_weights_dict),
    )
    return exported, nnx.State(loaded_weights_dict), metadata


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

    Note:
        This format relies on ``jaxlib`` runtime executable serialization and IFRT envelope
        framing. For portable long-term serving independent of ``jaxlib`` internals, prefer
        :func:`export_orbax_serving_bundle`.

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

    Raises:
        RuntimeError: If ``jax``/``jaxlib`` private compilation attributes or IFRT executable
            framing differ from the expected layout, or if external constant args remain.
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

    jaxlib_ver = _jaxlib_version()
    compiled_params = getattr(compiled, "_params", None)
    if compiled_params is None or not hasattr(compiled_params, "const_args"):
        msg = (
            f"Unsupported jax/jaxlib internal layout (jax=={jax.__version__}, "
            f"jaxlib=={jaxlib_ver}): compiled executable no longer exposes "
            "'_params.const_args' needed to verify self-contained PJRT constant embedding. "
            "Use export_orbax_serving_bundle() or export_stablehlo() for public-API serving export."
        )
        raise RuntimeError(msg)
    const_args = compiled_params.const_args
    const_args_count = len(const_args)
    if const_args_count != 0:
        msg = (
            f"Expected all model weights to be embedded as HLO constants (const_args == 0), "
            f"but compiled executable retained {const_args_count} external constant args."
        )
        raise RuntimeError(msg)

    runtime_exec = compiled.runtime_executable()
    if runtime_exec is None or not hasattr(runtime_exec, "serialize"):
        msg = (
            f"Compiled executable under jax=={jax.__version__} / jaxlib=={jaxlib_ver} "
            "does not expose a serializable PJRT runtime executable. "
            "Use export_orbax_serving_bundle() or export_stablehlo() instead."
        )
        raise RuntimeError(msg)
    raw_serialized = bytes(runtime_exec.serialize())
    if not raw_serialized:
        msg = (
            f"PJRT runtime_executable().serialize() returned empty bytes under "
            f"jaxlib=={jaxlib_ver}."
        )
        raise RuntimeError(msg)

    pjrt_bytes, stripped_bytes = _strip_ifrt_executable_header(raw_serialized)
    if _PJRT_IFRT_TAG in raw_serialized[:256] and stripped_bytes == 0:
        msg = (
            f"Detected 'pjrt_ifrt' envelope in serialized executable under "
            f"jaxlib=={jaxlib_ver}, but failed to strip its varint-delimited header. "
            "IFRT framing may have changed; use export_orbax_serving_bundle() instead."
        )
        raise RuntimeError(msg)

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
        jax_version=jax.__version__,
        jaxlib_version=jaxlib_ver,
    )
    meta_json = json.dumps(metadata.to_dict(), indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(out_dir / "metadata.json", meta_json)
    return metadata
