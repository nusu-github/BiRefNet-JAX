"""Data-free analytical Qwix quantization recipes and memory reporting for Flax NNX BiRefNet."""

import dataclasses
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import qwix
from flax import nnx
from qwix._src import qconfig
from qwix._src.core import conv_general, dot_general, einsum, numerics, qarray, stochastic_rounding
from qwix._src.providers import boxed_param
from qwix._src.utils import flax_util

from birefnet_jax.models import BiRefNet, BiRefNetOutput, DeformableConv2d, fold_eval_batch_norms
from birefnet_jax.types import Precision

_BIREFNET_SAFE_EXCLUDE_MODULES: tuple[str, ...] = (
    r"(?:^|.*/)patch_embed(?:s/0)?(?:/.*|$)",
    r"(?:^|.*/)conv_out1(?:/.*|$)",
    r"(?:^|.*/)(?:offset_conv|modulator_conv)(?:/.*|$)",
)
_NORM_SEGMENTS: frozenset[str] = frozenset({"norm", "norm1", "norm2", "norms"})
# Minimal 32-divisible spatial shape exercising every BiRefNet stage in <2 MiB during graph init.
_DUMMY_TRACE_HW: tuple[int, int] = (64, 64)
_DEFAULT_4BIT_GROUP_SIZE: int = 64


class QuantScheme(StrEnum):
    """Data-free analytical weight and dynamic activation quantization formats.

    - ``W8_INT8``: Symmetric per-output-channel 8-bit integer weights (4x smaller than FP32).
    - ``W4_NF4``: Groupwise NormalFloat 4-bit weights using exact standard-normal quantiles
      (packed 4-bit storage, ~7.5x smaller than FP32).
    - ``W4_INT4``: Groupwise symmetric 4-bit integer weights (packed 4-bit storage).
    - ``W8A8_INT8``: Per-channel INT8 weights with data-free dynamic per-activation INT8 scaling.
    - ``W8A8_FP8``: Per-channel E4M3FN FP8 weights with data-free dynamic FP8 activations.
    """

    W8_INT8 = "w8_int8"
    W4_NF4 = "w4_nf4"
    W4_INT4 = "w4_int4"
    W8A8_INT8 = "w8a8_int8"
    W8A8_FP8 = "w8a8_fp8"

    @property
    def is_weight_only(self) -> bool:
        """Return ``True`` when only model weights are quantized and activations stay float."""
        return self in {QuantScheme.W8_INT8, QuantScheme.W4_NF4, QuantScheme.W4_INT4}

    @property
    def is_4bit(self) -> bool:
        """Return ``True`` for 4-bit packed weight formats."""
        return self in {QuantScheme.W4_NF4, QuantScheme.W4_INT4}


class QuantExecution(StrEnum):
    """Execution mode for quantized kernels.

    - ``AUTO``: Store compressed ``QArray`` weights across all backends (packed 4-bit/8-bit buffers
      in HBM), using native quantized kernels where supported and fused on-the-fly dequantization
      into Tensor Core GEMMs/convolutions elsewhere.
    - ``INTEGER``: Require strict native quantized activation+weight kernels for every op; raises
      :class:`UnsupportedQuantizationError` when the scheme is weight-only or the backend cannot
      lower integer convolutions.
    - ``SIMULATED``: Force stateless dynamic fake-quantization via ``qwix.QtProvider`` without
      mutating storage dtypes.
    """

    AUTO = "auto"
    INTEGER = "integer"
    SIMULATED = "simulated"


class UnsupportedQuantizationError(RuntimeError):
    """Raised when a quantization scheme and execution mode are unsupported on the active device."""


@dataclass(frozen=True, slots=True)
class QuantRecipe:
    """Immutable data-free quantization recipe specifying format, grouping, and exclusions.

    All quantization scales and codebooks are derived analytically from weight tensors themselves
    (after optional exact ``BatchNorm`` folding) or dynamically per activation tensor at runtime,
    requiring zero training or calibration data.

    Attributes:
        scheme: Target weight/activation quantization format.
        execution: Compressed ``QArray`` vs strict-integer vs simulated execution strategy.
        module_path: Full-match regular expression selecting candidate NNX module paths.
        group_size: Optional subchannel group size along contracting input channels (defaults to
            ``64`` for 4-bit schemes and ``None`` for per-output-channel 8-bit schemes).
            Automatically adapts to the largest exact divisor ``<= group_size`` per tensor.
        weight_scale_method: Analytical weight range formula (``"absmax"``, ``"minmax"``, or
            ``"rms,<factor>"``).
        act_scale_method: Dynamic per-tensor activation range formula, or ``None`` for weight-only.
        fold_bn: Fold eval-mode ``Conv + BatchNorm`` pairs analytically in ``float32`` prior to
            quantizing weights.
        exclude_modules: Tuple of full-match regular expressions identifying module paths to keep
            in floating point.
    """

    scheme: QuantScheme = QuantScheme.W8_INT8
    execution: QuantExecution = QuantExecution.AUTO
    module_path: str = ".*"
    group_size: int | None = None
    weight_scale_method: str = "absmax"
    act_scale_method: str | None = None
    fold_bn: bool = True
    exclude_modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        try:
            re.compile(self.module_path)
        except re.error as exc:
            msg = f"Invalid module_path regex {self.module_path!r}: {exc}"
            raise ValueError(msg) from exc
        for pattern in self.exclude_modules:
            try:
                re.compile(pattern)
            except re.error as exc:
                msg = f"Invalid exclude_modules regex {pattern!r}: {exc}"
                raise ValueError(msg) from exc
        if self.group_size is not None and self.group_size < 1:
            msg = f"group_size must be >= 1 when specified, got {self.group_size}."
            raise ValueError(msg)

    @property
    def effective_group_size(self) -> int | None:
        """Resolved subchannel group size (defaults to 64 for 4-bit schemes)."""
        if self.group_size is not None:
            return self.group_size
        if self.scheme.is_4bit:
            return _DEFAULT_4BIT_GROUP_SIZE
        return None

    @property
    def effective_act_scale_method(self) -> str | None:
        """Resolved dynamic activation scaling method (``None`` for weight-only schemes)."""
        if self.scheme.is_weight_only:
            return None
        return self.act_scale_method if self.act_scale_method is not None else "absmax"

    @classmethod
    def w8_int8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        group_size: int | None = None,
        fold_bn: bool = True,
        exclude_modules: tuple[str, ...] = (),
    ) -> "QuantRecipe":
        """Analytical per-output-channel INT8 weight-only recipe."""
        return cls(
            scheme=QuantScheme.W8_INT8,
            execution=execution,
            group_size=group_size,
            act_scale_method=None,
            fold_bn=fold_bn,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def w4_nf4(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        group_size: int = _DEFAULT_4BIT_GROUP_SIZE,
        fold_bn: bool = True,
        exclude_modules: tuple[str, ...] = (),
    ) -> "QuantRecipe":
        """Analytical groupwise NormalFloat 4-bit (NF4) weight-only recipe."""
        return cls(
            scheme=QuantScheme.W4_NF4,
            execution=execution,
            group_size=group_size,
            act_scale_method=None,
            fold_bn=fold_bn,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def w4_int4(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        group_size: int = _DEFAULT_4BIT_GROUP_SIZE,
        fold_bn: bool = True,
        exclude_modules: tuple[str, ...] = (),
    ) -> "QuantRecipe":
        """Analytical groupwise symmetric INT4 weight-only recipe."""
        return cls(
            scheme=QuantScheme.W4_INT4,
            execution=execution,
            group_size=group_size,
            act_scale_method=None,
            fold_bn=fold_bn,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def w8a8_int8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        fold_bn: bool = True,
        exclude_modules: tuple[str, ...] = (),
    ) -> "QuantRecipe":
        """Analytical INT8 weights + data-free dynamic INT8 activations recipe."""
        return cls(
            scheme=QuantScheme.W8A8_INT8,
            execution=execution,
            act_scale_method="absmax",
            fold_bn=fold_bn,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def w8a8_fp8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        fold_bn: bool = True,
        exclude_modules: tuple[str, ...] = (),
    ) -> "QuantRecipe":
        """Analytical E4M3FN FP8 weights + data-free dynamic FP8 activations recipe."""
        return cls(
            scheme=QuantScheme.W8A8_FP8,
            execution=execution,
            act_scale_method="absmax",
            fold_bn=fold_bn,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def birefnet_safe(
        cls,
        scheme: QuantScheme = QuantScheme.W8_INT8,
        execution: QuantExecution = QuantExecution.AUTO,
        *,
        group_size: int | None = None,
        fold_bn: bool = True,
    ) -> "QuantRecipe":
        """Data-free recipe keeping BiRefNet's sensitive I/O and offset heads in float precision.

        Excludes the RGB input stem (``patch_embed`` on Swin and ``patch_embeds/0`` on PVTv2),
        sub-pixel deformable sampling predictors (``offset_conv``, ``modulator_conv``), and the
        final 1-channel prediction head (``conv_out1``), while quantizing the encoder/decoder body.
        """
        act_scale = None if scheme.is_weight_only else "absmax"
        return cls(
            scheme=scheme,
            execution=execution,
            group_size=group_size,
            act_scale_method=act_scale,
            fold_bn=fold_bn,
            exclude_modules=_BIREFNET_SAFE_EXCLUDE_MODULES,
        )


@dataclass(frozen=True, slots=True)
class ModelMemoryReport:
    """Physical and logical byte footprint summary for an NNX model's state tensors.

    Attributes:
        packed_bytes: Logical bit-packed byte count (0.5 B/elem for 4-bit, 1 B/elem for 8-bit).
        device_bytes: Actual bytes reported by JAX on the resident device.
        param_elements: Total scalar element count across all numeric state leaves.
        tensor_count: Number of numeric array leaves in the model state.
        by_dtype: Mapping from dtype name to logical packed byte count.
    """

    packed_bytes: int
    device_bytes: int
    param_elements: int
    tensor_count: int
    by_dtype: dict[str, int]

    @property
    def packed_mib(self) -> float:
        """Logical bit-packed size in MiB."""
        return float(self.packed_bytes) / float(1024 * 1024)

    @property
    def device_mib(self) -> float:
        """On-device resident size in MiB."""
        return float(self.device_bytes) / float(1024 * 1024)


@dataclass(frozen=True, slots=True)
class QuantizationEvalReport:
    """Quality comparison between a full-precision model and its quantized counterpart.

    Attributes:
        num_samples: Total number of evaluated images across all input batches.
        mae: Mean absolute error between full-precision and quantized sigmoid probability masks.
        max_abs_diff: Maximum per-pixel absolute difference between sigmoid probability masks.
        mask_iou: Mean binary mask Intersection-over-Union at the evaluation threshold.
    """

    num_samples: int
    mae: float
    max_abs_diff: float
    mask_iou: float


def _logical_dtype_bits(dtype: jnp.dtype) -> int:
    name = jnp.dtype(dtype).name
    if name in {"int4", "uint4"}:
        return 4
    if name in {"bool", "int8", "uint8", "float8_e4m3fn", "float8_e5m2"}:
        return 8
    return jnp.dtype(dtype).itemsize * 8


def estimate_model_bytes(model: nnx.Module) -> ModelMemoryReport:
    """Compute exact logical bit-packed and on-device memory footprint of ``model``."""
    _, state = nnx.split(model)
    packed_total = 0
    device_total = 0
    elem_total = 0
    tensor_count = 0
    by_dtype: Counter[str] = Counter()

    for leaf in jax.tree.leaves(state):
        if isinstance(leaf, jax.Array) and not jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            bits = _logical_dtype_bits(leaf.dtype)
            logical_b = (leaf.size * bits + 7) // 8
            try:
                dev_b = leaf.on_device_size_in_bytes()
            except Exception:
                dev_b = leaf.nbytes
            dtype_name = jnp.dtype(leaf.dtype).name
            packed_total += logical_b
            device_total += dev_b
            elem_total += leaf.size
            tensor_count += 1
            by_dtype[dtype_name] += logical_b

    return ModelMemoryReport(
        packed_bytes=packed_total,
        device_bytes=device_total,
        param_elements=elem_total,
        tensor_count=tensor_count,
        by_dtype=dict(sorted(by_dtype.items())),
    )


def _scheme_qtypes(scheme: QuantScheme) -> tuple[Any, Any | None]:
    if scheme is QuantScheme.W8_INT8:
        return jnp.int8, None
    if scheme is QuantScheme.W4_NF4:
        return "nf4", None
    if scheme is QuantScheme.W4_INT4:
        return jnp.int4, None
    if scheme is QuantScheme.W8A8_INT8:
        return jnp.int8, jnp.int8
    return jnp.float8_e4m3fn, jnp.float8_e4m3fn


def _resolve_divisor_tile(dim: int, target_tile: int | float | None) -> int | float | None:
    """Resolve ``target_tile`` to the largest exact divisor of ``dim`` ``<= target_tile``."""
    if target_tile is None or isinstance(target_tile, float):
        return target_tile
    if target_tile <= 1 or dim <= target_tile:
        return None
    if dim % target_tile == 0:
        return target_tile
    for cand in range(target_tile - 1, 15, -1):
        if dim % cand == 0:
            return cand
    return None


def _with_float32_scale(val: Any) -> Any:
    """Promote a ``QArray``'s scale to float32 so int32/fp32 accumulators never overflow float16."""
    if isinstance(val, qarray.QArray) and val.scale.dtype == jnp.float16:
        return dataclasses.replace(val, scale=val.scale.astype(jnp.float32))
    return val


def _make_with_aux(
    arr: qarray.QArray, how: qarray.HowToQuantize
) -> boxed_param.WithAux[qarray.QArray]:
    ctor: Any = boxed_param.WithAux
    return cast("boxed_param.WithAux[qarray.QArray]", ctor(arr, how))


def _quantize_param_with_scale_dtype(
    name: str,
    value: jax.Array,
    how: qarray.HowToQuantize,
    scale_dtype: jnp.dtype,
    *,
    qarray_module: Any = qarray,
) -> boxed_param.WithAux[qarray.QArray]:
    """Quantize parameter ``value`` in float32 precision and store ``scale`` in ``scale_dtype``."""
    q_arr = qarray_module.quantize(value.astype(jnp.float32), how)
    if jnp.dtype(q_arr.scale.dtype) != scale_dtype:
        q_arr = dataclasses.replace(q_arr, scale=q_arr.scale.astype(scale_dtype))
    unboxed = _make_with_aux(q_arr, how)

    module = flax_util.get_current_module()
    if isinstance(module, nnx.Module):
        param = getattr(module, name)
        boxed = jax.tree.map(
            lambda leaf: flax_util.update_boxed(param, value=leaf),
            unboxed,
        )
        setattr(module, name, boxed)
    return unboxed


class _AnalyticalPtqProvider(qwix.PtqProvider):
    """Data-free PTQ provider storing compressed ``QArray`` weights across Linear and Conv ops.

    Extends ``qwix.PtqProvider`` with:
    1. Weight-only ``conv_general_dilated`` ``QArray`` storage (supporting per-output-channel and
       divisor-safe input-channel groupwise tiling).
    2. Automatic divisor-safe subchannel ``tile_size`` resolution on contracting dimensions.
    3. Fused prologue dequantization for mixed ``(float_act, QArray_weight)`` GEMMs so FP16
       activations never overflow 16-bit accumulators on unscaled integer weights.
    4. Safe dynamic fake-quantized activation fallback for GPU ``W8A8_INT8`` convolutions where
       cuDNN lacks integer lowering while still storing weights as compressed ``int8`` ``QArray``s.
    """

    def __init__(
        self,
        rules: Sequence[qwix.QuantizationRule],
        *,
        gpu_act_dequant_fallback: bool = False,
        scale_dtype: jnp.dtype | None = None,
    ) -> None:
        super().__init__(rules)
        self._gpu_act_dequant_fallback = gpu_act_dequant_fallback
        self._scale_dtype = scale_dtype

    def _target_scale_dtype(self, lhs_dtype: jnp.dtype) -> jnp.dtype:
        if self._scale_dtype is not None:
            return self._scale_dtype
        if numerics.should_quantize(lhs_dtype):
            return jnp.dtype(lhs_dtype)
        return jnp.dtype(jnp.float32)

    def dot_general(
        self,
        lhs: jax.Array,
        rhs: jax.Array | boxed_param.WithAux[qarray.QArray],
        dimension_numbers: jax.lax.DotDimensionNumbers,
        precision: jax.lax.PrecisionLike = None,
        preferred_element_type: jax.typing.DTypeLike | None = None,
        *,
        out_sharding: jax.sharding.NamedSharding | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        rule, op_id = self._get_current_rule_and_op_id("dot_general")
        if rule is None or rule.weight_qtype is None:
            return jax.lax.dot_general(
                lhs,
                cast("jax.Array", rhs),
                dimension_numbers,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
                **kwargs,
            )
        qconfig.check_unsupported_options("Quantized dot_general", kwargs)

        lhs_ca, rhs_ca = dimension_numbers[0]
        raw_tile = boxed_param._get_tile_size(rule.tile_size, rule.weight_qtype)
        eff_tile = _resolve_divisor_tile(rhs.shape[rhs_ca[-1]], raw_tile) if rhs_ca else None
        s_dtype = self._target_scale_dtype(lhs.dtype)

        rhs_val: jax.Array | qarray.QArray
        if isinstance(rhs, boxed_param.WithAux):
            rhs_val = rhs.array
        elif weight_name := flax_util.find_param(rhs):
            rhs_how = dot_general.get_how_to_quantize(
                dimension_numbers=dimension_numbers,
                ndims=(len(lhs.shape), len(rhs.shape)),
                for_lhs=False,
                tile_size=eff_tile,
                qtype=rule.weight_qtype,
                calibration_method=rule.weight_calibration_method,
            )
            rhs_val = _quantize_param_with_scale_dtype(
                weight_name,
                rhs,
                rhs_how,
                s_dtype,
                qarray_module=self._qarray_module,
            ).array
        else:
            # Activation-activation matmuls (e.g. attention Q@K^T, P@V) and fused projections using
            # already-unboxed/excluded weights pass straight through without fake-quantizing rhs.
            return jax.lax.dot_general(
                lhs,
                rhs,
                dimension_numbers,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
                **kwargs,
            )

        lhs_orig_dtype = lhs.dtype
        lhs_val: jax.Array | qarray.QArray = lhs
        if rule.act_qtype is not None:
            lhs_tile = _resolve_divisor_tile(lhs.shape[lhs_ca[-1]], eff_tile) if lhs_ca else None
            lhs_how = dot_general.get_how_to_quantize(
                dimension_numbers=dimension_numbers,
                ndims=(len(lhs.shape), len(rhs.shape)),
                for_lhs=True,
                tile_size=lhs_tile,
                qtype=rule.act_qtype,
                calibration_method=rule.act_calibration_method or "absmax",
            )
            lhs_val = boxed_param.quantize_act(
                lhs,
                lhs_how,
                rule,
                f"{op_id}_lhs",
                _qarray_module=self._qarray_module,
            )

        # For weight-only QArray GEMMs, dequantize inside XLA's fused GEMM prologue so FP16
        # inputs execute on Tensor Cores with internal FP32 MMA accumulation instead of
        # overflowing FP16 accumulators on unscaled [-128, 127] integers.
        if isinstance(rhs_val, qarray.QArray) and not isinstance(lhs_val, qarray.QArray):
            rhs_fp = qarray.dequantize(rhs_val).astype(lhs_val.dtype)
            return jax.lax.dot_general(
                lhs_val,
                rhs_fp,
                dimension_numbers,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
                **kwargs,
            )

        # For quantized QArray x QArray ops with FP16 inputs/scales, keep post-GEMM rescaling in
        # float32 (and FP32 accumulation for FP8) because JAX promotes ``int32 * float16`` to
        # ``float16``, overflowing integer accumulators > 65504 to inf/NaN prior to rescaling.
        acc_type = preferred_element_type
        if (
            isinstance(lhs_val, qarray.QArray)
            and isinstance(rhs_val, qarray.QArray)
            and lhs_orig_dtype == jnp.float16
            and not self._gpu_act_dequant_fallback
        ):
            if acc_type is None and "float8" in jnp.dtype(rhs_val.qvalue.dtype).name:
                acc_type = jnp.float32
            out = self._dot_general_fn(
                _with_float32_scale(lhs_val),
                _with_float32_scale(rhs_val),
                dimension_numbers,
                preferred_element_type=acc_type,
                out_sharding=out_sharding,
            )
            return out.astype(lhs_orig_dtype)

        # On GPU, cuBLASLt lacks s8x8/fp8x8 heuristics for arbitrary spatial/window dimensions
        # (e.g. 7x7=49 Swin window tokens) and pre-Hopper architectures; dequantizing inside the
        # fused XLA prologue keeps weights stored as 8-bit QArrays while using Tensor Core GEMMs.
        if self._gpu_act_dequant_fallback and (
            isinstance(lhs_val, qarray.QArray) or isinstance(rhs_val, qarray.QArray)
        ):
            lhs_fp = (
                qarray.dequantize(lhs_val).astype(lhs_orig_dtype)
                if isinstance(lhs_val, qarray.QArray)
                else lhs_val
            )
            rhs_fp = (
                qarray.dequantize(rhs_val).astype(lhs_orig_dtype)
                if isinstance(rhs_val, qarray.QArray)
                else rhs_val
            )
            return jax.lax.dot_general(
                lhs_fp,
                rhs_fp,
                dimension_numbers,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
                **kwargs,
            )

        return self._dot_general_fn(
            lhs_val,
            rhs_val,
            dimension_numbers,
            preferred_element_type=acc_type,
            out_sharding=out_sharding,
        )

    def einsum(
        self,
        einsum_str: str,
        *operands: Any,
        precision: jax.lax.PrecisionLike = None,
        preferred_element_type: jax.typing.DTypeLike | None = None,
        _dot_general: Callable[..., jax.Array] = jax.lax.dot_general,
        out_sharding: Any = None,
    ) -> jax.Array:
        rule, op_id = self._get_current_rule_and_op_id("einsum")
        if rule is None or rule.weight_qtype is None or len(operands) != 2:
            return jnp.einsum(
                einsum_str,
                *operands,
                precision=precision,
                preferred_element_type=preferred_element_type,
                _dot_general=_dot_general,
                out_sharding=out_sharding,
            )

        lhs, rhs = operands
        s_dtype = self._target_scale_dtype(lhs.dtype)
        rhs_val: Any
        if isinstance(rhs, boxed_param.WithAux):
            rhs_val = rhs.array
        elif weight_name := flax_util.find_param(rhs):
            rhs_how = einsum.get_how_to_quantize(
                einsum_str=einsum_str,
                ndims=(len(lhs.shape), len(rhs.shape)),
                for_lhs=False,
                tile_size=None,
                qtype=rule.weight_qtype,
                calibration_method=rule.weight_calibration_method,
            )
            rhs_val = _quantize_param_with_scale_dtype(
                weight_name,
                rhs,
                rhs_how,
                s_dtype,
                qarray_module=self._qarray_module,
            ).array
        else:
            return jnp.einsum(
                einsum_str,
                *operands,
                precision=precision,
                preferred_element_type=preferred_element_type,
                _dot_general=_dot_general,
                out_sharding=out_sharding,
            )

        lhs_orig_dtype = lhs.dtype
        lhs_val: Any = lhs
        if rule.act_qtype is not None:
            lhs_how = einsum.get_how_to_quantize(
                einsum_str=einsum_str,
                ndims=(len(lhs.shape), len(rhs.shape)),
                for_lhs=True,
                tile_size=None,
                qtype=rule.act_qtype,
                calibration_method=rule.act_calibration_method or "absmax",
            )
            lhs_val = boxed_param.quantize_act(
                lhs,
                lhs_how,
                rule,
                f"{op_id}_lhs",
                _qarray_module=self._qarray_module,
            )

        if isinstance(rhs_val, qarray.QArray) and not isinstance(lhs_val, qarray.QArray):
            return jnp.einsum(
                einsum_str,
                lhs_val,
                qarray.dequantize(rhs_val).astype(lhs_val.dtype),
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
            )
        if (
            isinstance(lhs_val, qarray.QArray)
            and isinstance(rhs_val, qarray.QArray)
            and (
                self._gpu_act_dequant_fallback
                or (
                    lhs_orig_dtype == jnp.float16
                    and "float8" in jnp.dtype(rhs_val.qvalue.dtype).name
                )
            )
        ):
            lhs_fp = qarray.dequantize(lhs_val).astype(lhs_orig_dtype)
            rhs_fp = qarray.dequantize(rhs_val).astype(lhs_orig_dtype)
            return jnp.einsum(
                einsum_str,
                lhs_fp,
                rhs_fp,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
            )
        if (
            isinstance(lhs_val, qarray.QArray)
            and isinstance(rhs_val, qarray.QArray)
            and lhs_orig_dtype == jnp.float16
            and not self._gpu_act_dequant_fallback
        ):
            return self._einsum_fn(
                einsum_str,
                _with_float32_scale(lhs_val),
                _with_float32_scale(rhs_val),
            ).astype(lhs_orig_dtype)
        return self._einsum_fn(einsum_str, lhs_val, rhs_val)

    def conv_general_dilated(
        self,
        lhs: jax.Array,
        rhs: jax.Array | boxed_param.WithAux[qarray.QArray],
        window_strides: Sequence[int],
        padding: str | Sequence[tuple[int, int]],
        lhs_dilation: Sequence[int] | None = None,
        rhs_dilation: Sequence[int] | None = None,
        dimension_numbers: jax.lax.ConvGeneralDilatedDimensionNumbers = None,
        feature_group_count: int = 1,
        batch_group_count: int = 1,
        precision: jax.lax.PrecisionLike = None,
        preferred_element_type: jax.typing.DTypeLike | None = None,
        out_sharding: Any = None,
    ) -> jax.Array:
        rule, op_id = self._get_current_rule_and_op_id("conv_general_dilated")
        if rule is None or rule.weight_qtype is None:
            return jax.lax.conv_general_dilated(
                lhs,
                cast("jax.Array", rhs),
                window_strides,
                padding,
                lhs_dilation,
                rhs_dilation,
                dimension_numbers,
                feature_group_count,
                batch_group_count,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
            )

        dnums = jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers)
        s_dtype = self._target_scale_dtype(lhs.dtype)
        use_weight_only_conv = rule.act_qtype is None or self._gpu_act_dequant_fallback

        rhs_val: jax.Array | qarray.QArray
        if isinstance(rhs, boxed_param.WithAux):
            rhs_val = rhs.array
        elif weight_name := flax_util.find_param(rhs):
            out_axis = dnums.rhs_spec[0]
            in_axis = dnums.rhs_spec[1]
            raw_tile = (
                boxed_param._get_tile_size(rule.tile_size, rule.weight_qtype)
                if use_weight_only_conv
                else None
            )
            eff_tile = _resolve_divisor_tile(rhs.shape[in_axis], raw_tile)
            tiled_axes = {in_axis: eff_tile} if eff_tile is not None else {}
            rhs_how = qarray.HowToQuantize(
                qtype=rule.weight_qtype,
                channelwise_axes=[out_axis],
                tiled_axes=tiled_axes,
                calibration_method=rule.weight_calibration_method,
            )
            rhs_val = _quantize_param_with_scale_dtype(
                weight_name,
                rhs,
                rhs_how,
                s_dtype,
                qarray_module=self._qarray_module,
            ).array
        else:
            return jax.lax.conv_general_dilated(
                lhs,
                rhs,
                window_strides,
                padding,
                lhs_dilation,
                rhs_dilation,
                dnums,
                feature_group_count,
                batch_group_count,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
            )

        if rule.act_qtype is None:
            rhs_fp = (
                qarray.dequantize(rhs_val).astype(lhs.dtype)
                if isinstance(rhs_val, qarray.QArray)
                else rhs_val
            )
            return jax.lax.conv_general_dilated(
                lhs,
                rhs_fp,
                window_strides,
                padding,
                lhs_dilation,
                rhs_dilation,
                dnums,
                feature_group_count,
                batch_group_count,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
            )

        lhs_how = conv_general.get_how_to_quantize(
            dimension_numbers=dnums,
            for_lhs=True,
            qtype=rule.act_qtype,
            calibration_method=rule.act_calibration_method or "absmax",
        )
        lhs_q = boxed_param.quantize_act(
            lhs,
            lhs_how,
            rule,
            f"{op_id}_lhs",
            _qarray_module=self._qarray_module,
        )

        if self._gpu_act_dequant_fallback:
            lhs_deq = qarray.dequantize(lhs_q).astype(lhs.dtype)
            rhs_deq = (
                qarray.dequantize(rhs_val).astype(lhs.dtype)
                if isinstance(rhs_val, qarray.QArray)
                else rhs_val
            )
            return jax.lax.conv_general_dilated(
                lhs_deq,
                rhs_deq,
                window_strides,
                padding,
                lhs_dilation,
                rhs_dilation,
                dnums,
                feature_group_count,
                batch_group_count,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
            )

        lhs_orig_dtype = lhs.dtype
        acc_type = preferred_element_type
        if (
            lhs_orig_dtype == jnp.float16
            and isinstance(lhs_q, qarray.QArray)
            and isinstance(rhs_val, qarray.QArray)
        ):
            if acc_type is None and "float8" in jnp.dtype(rhs_val.qvalue.dtype).name:
                acc_type = jnp.float32
            return self._conv_general_dilated_fn(
                _with_float32_scale(lhs_q),
                _with_float32_scale(rhs_val),
                window_strides,
                padding,
                lhs_dilation,
                rhs_dilation,
                dnums,
                feature_group_count,
                batch_group_count,
                preferred_element_type=acc_type,
                out_sharding=out_sharding,
            ).astype(lhs_orig_dtype)

        return self._conv_general_dilated_fn(
            lhs_q,
            rhs_val,
            window_strides,
            padding,
            lhs_dilation,
            rhs_dilation,
            dnums,
            feature_group_count,
            batch_group_count,
            out_sharding=out_sharding,
        )


def _detect_platform(sample_input: jax.Array | None, model: nnx.Module) -> str:
    if sample_input is not None:
        device = getattr(sample_input, "device", None)
        platform = getattr(device, "platform", None)
        if isinstance(platform, str):
            return platform.lower()
    for leaf in jax.tree.leaves(nnx.state(model)):
        if isinstance(leaf, jax.Array):
            devs = leaf.devices()
            if devs:
                return next(iter(devs)).platform.lower()
    return jax.devices()[0].platform.lower()


def _detect_device_and_dtype(
    sample_input: jax.Array | None,
    model: nnx.Module,
) -> tuple[Any, jnp.dtype]:
    if sample_input is not None:
        devs = sample_input.devices()
        dev = next(iter(devs)) if devs else jax.devices()[0]
        return dev, jnp.dtype(sample_input.dtype)

    dtype = (
        model.config.precision.to_dtype() if isinstance(model, BiRefNet) else jnp.dtype(jnp.float32)
    )
    for leaf in jax.tree.leaves(nnx.state(model)):
        if isinstance(leaf, jax.Array):
            devs = leaf.devices()
            if devs:
                return next(iter(devs)), dtype
    probe = jnp.empty((0,), dtype=jnp.float32)
    probe_devs = probe.devices()
    return (next(iter(probe_devs)) if probe_devs else jax.devices()[0]), dtype


def _with_quant_exclusions(
    main_rule: qwix.QuantizationRule,
    exclude_modules: tuple[str, ...],
) -> list[qwix.QuantizationRule]:
    """Prepend no-op rules for excluded module paths ahead of ``main_rule``."""
    return [*(qwix.QuantizationRule(module_path=p) for p in exclude_modules), main_rule]


def _with_qt_exclusions(
    main_rule: qwix.QtRule,
    exclude_modules: tuple[str, ...],
) -> list[qwix.QtRule]:
    """Prepend no-op ``QtRule`` entries for excluded module paths ahead of ``main_rule``."""
    return [*(qwix.QtRule(module_path=p) for p in exclude_modules), main_rule]


def _maybe_attach_sr_noise(
    how: qarray.HowToQuantize,
    ndim: int,
    *,
    enabled: bool,
) -> qarray.HowToQuantize:
    """Attach unbiased uniform stochastic-rounding noise when QAT training SR is active."""
    if not enabled:
        return how
    try:
        cur_mod = flax_util.get_current_module()
    except ValueError:
        return how
    if not getattr(cur_mod, "birefnet_sr_enabled", False):
        return how
    key = flax_util.make_rng("stochastic_rounding")
    noise_fn = stochastic_rounding.get_noise_fn(
        method="uniform",
        key=key,
        channelwise_noise_axes=tuple(range(ndim)),
    )
    return dataclasses.replace(how, noise_fn=noise_fn)


def _ste_fake_quantize(x: jax.Array, how: qarray.HowToQuantize) -> jax.Array:
    """Apply analytical quantize->dequantize with a Straight-Through Estimator gradient.

    When ``how.noise_fn`` is set, integer formats apply uniform stochastic rounding inside
    ``qarray.quantize``, while ``float8_e4m3fn`` applies unbiased ULP-scaled uniform dither
    prior to E4M3FN rounding.
    """
    x_f32 = x.astype(jnp.float32)
    if how.noise_fn is not None and how.qtype in {jnp.float8_e4m3fn, "float8_e4m3fn"}:
        # Compute per-element scale first, then dither by ULP in E4M3FN (3 mantissa bits,
        # subnormal step 2^-9) before round-to-nearest-even cast.
        how_no_noise = dataclasses.replace(how, noise_fn=None)
        base_q = qarray.quantize(x_f32, how_no_noise)
        safe_scale = jnp.where(base_q.scale > 0.0, base_q.scale, 1.0)
        scaled = x_f32 / safe_scale
        _, exp = jnp.frexp(scaled)
        e4m3_ulp = jnp.maximum(jnp.ldexp(1.0, exp - 4), jnp.asarray(2.0**-9, dtype=jnp.float32))
        dithered = (scaled + how.noise_fn(scaled.shape) * e4m3_ulp) * safe_scale
        q_deq = qarray.dequantize(qarray.quantize(dithered, how_no_noise)).astype(x.dtype)
        return x + jax.lax.stop_gradient(q_deq - x)

    q_deq = qarray.dequantize(qarray.quantize(x_f32, how)).astype(x.dtype)
    return x + jax.lax.stop_gradient(q_deq - x)


class _AnalyticalQtProvider(qwix.QtProvider):
    """Cross-backend STE fake-quantization provider for ``SIMULATED`` PTQ and QAT.

    Executes analytical ``quantize -> dequantize`` with Straight-Through Estimator gradients across
    Linear and Conv ops so 3-channel RGB stems, subchannel 4-bit groups, and arbitrary window sizes
    lower cleanly on CPU, GPU (cuDNN/cuBLASLt), and TPU without integer kernel restrictions.
    """

    def __init__(
        self,
        rules: Sequence[qwix.QtRule],
        *,
        stochastic_rounding: bool = False,
    ) -> None:
        super().__init__(rules)
        self._stochastic_rounding = stochastic_rounding

    def dot_general(
        self,
        lhs: jax.Array,
        rhs: jax.Array,
        dimension_numbers: jax.lax.DotDimensionNumbers,
        precision: jax.lax.PrecisionLike = None,
        preferred_element_type: jax.typing.DTypeLike | None = None,
        *,
        out_sharding: Any = None,
        **kwargs: Any,
    ) -> jax.Array:
        rule, _ = self._get_current_rule_and_op_id("dot_general")
        if rule is None or rule.weight_qtype is None or not flax_util.find_param(rhs):
            return jax.lax.dot_general(
                lhs,
                rhs,
                dimension_numbers,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
                **kwargs,
            )
        qconfig.check_unsupported_options("Quantized dot_general", kwargs)
        lhs_ca, rhs_ca = dimension_numbers[0]
        raw_tile = boxed_param._get_tile_size(rule.tile_size, rule.weight_qtype)
        eff_tile = _resolve_divisor_tile(rhs.shape[rhs_ca[-1]], raw_tile) if rhs_ca else None
        rhs_how = _maybe_attach_sr_noise(
            dot_general.get_how_to_quantize(
                dimension_numbers=dimension_numbers,
                ndims=(len(lhs.shape), len(rhs.shape)),
                for_lhs=False,
                tile_size=eff_tile,
                qtype=rule.weight_qtype,
                calibration_method=rule.weight_calibration_method,
            ),
            rhs.ndim,
            enabled=self._stochastic_rounding,
        )
        rhs_q = _ste_fake_quantize(rhs, rhs_how)
        lhs_q = lhs
        if rule.act_qtype is not None:
            lhs_tile = _resolve_divisor_tile(lhs.shape[lhs_ca[-1]], eff_tile) if lhs_ca else None
            lhs_how = _maybe_attach_sr_noise(
                dot_general.get_how_to_quantize(
                    dimension_numbers=dimension_numbers,
                    ndims=(len(lhs.shape), len(rhs.shape)),
                    for_lhs=True,
                    tile_size=lhs_tile,
                    qtype=rule.act_qtype,
                    calibration_method=rule.act_calibration_method or "absmax",
                ),
                lhs.ndim,
                enabled=self._stochastic_rounding,
            )
            lhs_q = _ste_fake_quantize(lhs, lhs_how)
        return jax.lax.dot_general(
            lhs_q,
            rhs_q,
            dimension_numbers,
            precision=precision,
            preferred_element_type=preferred_element_type,
            out_sharding=out_sharding,
            **kwargs,
        )

    def einsum(
        self,
        einsum_str: str,
        *operands: jax.Array,
        precision: jax.lax.PrecisionLike = None,
        preferred_element_type: jax.typing.DTypeLike | None = None,
        _dot_general: Callable[..., jax.Array] = jax.lax.dot_general,
        out_sharding: Any = None,
    ) -> jax.Array:
        rule, _ = self._get_current_rule_and_op_id("einsum")
        if (
            rule is None
            or rule.weight_qtype is None
            or len(operands) != 2
            or not flax_util.find_param(operands[1])
        ):
            return jnp.einsum(
                einsum_str,
                *operands,
                precision=precision,
                preferred_element_type=preferred_element_type,
                _dot_general=_dot_general,
                out_sharding=out_sharding,
            )
        lhs, rhs = operands
        rhs_how = _maybe_attach_sr_noise(
            einsum.get_how_to_quantize(
                einsum_str=einsum_str,
                ndims=(len(lhs.shape), len(rhs.shape)),
                for_lhs=False,
                tile_size=None,
                qtype=rule.weight_qtype,
                calibration_method=rule.weight_calibration_method,
            ),
            rhs.ndim,
            enabled=self._stochastic_rounding,
        )
        rhs_q = _ste_fake_quantize(rhs, rhs_how)
        lhs_q = lhs
        if rule.act_qtype is not None:
            lhs_how = _maybe_attach_sr_noise(
                einsum.get_how_to_quantize(
                    einsum_str=einsum_str,
                    ndims=(len(lhs.shape), len(rhs.shape)),
                    for_lhs=True,
                    tile_size=None,
                    qtype=rule.act_qtype,
                    calibration_method=rule.act_calibration_method or "absmax",
                ),
                lhs.ndim,
                enabled=self._stochastic_rounding,
            )
            lhs_q = _ste_fake_quantize(lhs, lhs_how)
        return jnp.einsum(
            einsum_str,
            lhs_q,
            rhs_q,
            precision=precision,
            preferred_element_type=preferred_element_type,
            _dot_general=_dot_general,
            out_sharding=out_sharding,
        )

    def conv_general_dilated(
        self,
        lhs: jax.Array,
        rhs: jax.Array,
        window_strides: Sequence[int],
        padding: str | Sequence[tuple[int, int]],
        lhs_dilation: Sequence[int] | None = None,
        rhs_dilation: Sequence[int] | None = None,
        dimension_numbers: jax.lax.ConvGeneralDilatedDimensionNumbers = None,
        feature_group_count: int = 1,
        batch_group_count: int = 1,
        precision: jax.lax.PrecisionLike = None,
        preferred_element_type: jax.typing.DTypeLike | None = None,
        out_sharding: Any = None,
    ) -> jax.Array:
        rule, _ = self._get_current_rule_and_op_id("conv_general_dilated")
        if rule is None or rule.weight_qtype is None or not flax_util.find_param(rhs):
            return jax.lax.conv_general_dilated(
                lhs,
                rhs,
                window_strides,
                padding,
                lhs_dilation=lhs_dilation,
                rhs_dilation=rhs_dilation,
                dimension_numbers=dimension_numbers,
                feature_group_count=feature_group_count,
                batch_group_count=batch_group_count,
                precision=precision,
                preferred_element_type=preferred_element_type,
                out_sharding=out_sharding,
            )
        dnums = jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers)
        out_axis = dnums.rhs_spec[0]
        in_axis = dnums.rhs_spec[1]
        raw_tile = boxed_param._get_tile_size(rule.tile_size, rule.weight_qtype)
        eff_tile = _resolve_divisor_tile(rhs.shape[in_axis], raw_tile)
        tiled_axes = {in_axis: eff_tile} if eff_tile is not None else {}
        rhs_how = _maybe_attach_sr_noise(
            qarray.HowToQuantize(
                qtype=rule.weight_qtype,
                channelwise_axes=[out_axis],
                tiled_axes=tiled_axes,
                calibration_method=rule.weight_calibration_method,
            ),
            rhs.ndim,
            enabled=self._stochastic_rounding,
        )
        rhs_q = _ste_fake_quantize(rhs, rhs_how)
        lhs_q = lhs
        if rule.act_qtype is not None:
            lhs_how = _maybe_attach_sr_noise(
                conv_general.get_how_to_quantize(
                    dimension_numbers=dnums,
                    for_lhs=True,
                    qtype=rule.act_qtype,
                    calibration_method=rule.act_calibration_method or "absmax",
                ),
                lhs.ndim,
                enabled=self._stochastic_rounding,
            )
            lhs_q = _ste_fake_quantize(lhs, lhs_how)
        return jax.lax.conv_general_dilated(
            lhs_q,
            rhs_q,
            window_strides,
            padding,
            lhs_dilation=lhs_dilation,
            rhs_dilation=rhs_dilation,
            dimension_numbers=dnums,
            feature_group_count=feature_group_count,
            batch_group_count=batch_group_count,
            precision=precision,
            preferred_element_type=preferred_element_type,
            out_sharding=out_sharding,
        )


def _build_ptq_provider(
    recipe: QuantRecipe,
    platform: str,
    scale_dtype: jnp.dtype,
) -> qwix.QuantizationProvider:
    weight_qtype, act_qtype = _scheme_qtypes(recipe.scheme)
    group_size = recipe.effective_group_size
    act_scale = recipe.effective_act_scale_method
    is_gpu = platform in {"gpu", "cuda"}

    if recipe.execution is QuantExecution.INTEGER:
        if recipe.scheme.is_weight_only:
            msg = (
                f"{recipe.scheme.value} weight-only quantization does not quantize activations "
                "and cannot use execution='integer'. Use execution='auto' for compressed QArray "
                "weights or execution='simulated' for fake-quantization."
            )
            raise UnsupportedQuantizationError(msg)
        if recipe.scheme is QuantScheme.W8A8_INT8 and is_gpu:
            msg = (
                "W8A8_INT8 with execution='integer' cannot be lowered to cuDNN integer "
                "convolutions on GPU when convolutional channels are not multiples of 4 (such as "
                "RGB 3-channel input stems). Use execution='auto' on GPU for compressed INT8 "
                "QArray weights, or run integer PTQ on CPU."
            )
            raise UnsupportedQuantizationError(msg)

    act_static = False if act_qtype is not None else None

    if recipe.execution is QuantExecution.SIMULATED:
        return _AnalyticalQtProvider(
            _with_qt_exclusions(
                qwix.QtRule(
                    module_path=recipe.module_path,
                    weight_qtype=weight_qtype,
                    act_qtype=act_qtype,
                    tile_size=group_size,
                    act_static_scale=act_static,
                    weight_calibration_method=recipe.weight_scale_method,
                    act_calibration_method=act_scale,
                ),
                recipe.exclude_modules,
            ),
            stochastic_rounding=False,
        )

    rules = _with_quant_exclusions(
        qwix.QuantizationRule(
            module_path=recipe.module_path,
            weight_qtype=weight_qtype,
            act_qtype=act_qtype,
            tile_size=group_size,
            act_static_scale=act_static,
            weight_calibration_method=recipe.weight_scale_method,
            act_calibration_method=act_scale,
        ),
        recipe.exclude_modules,
    )
    gpu_act_fallback = is_gpu and act_qtype is not None
    return _AnalyticalPtqProvider(
        rules,
        gpu_act_dequant_fallback=gpu_act_fallback,
        scale_dtype=scale_dtype,
    )


def _build_qat_provider(
    recipe: QuantRecipe,
    *,
    stochastic_rounding: bool = False,
) -> qwix.QuantizationProvider:
    weight_qtype, act_qtype = _scheme_qtypes(recipe.scheme)
    act_static = False if act_qtype is not None else None
    return _AnalyticalQtProvider(
        _with_qt_exclusions(
            qwix.QtRule(
                module_path=recipe.module_path,
                weight_qtype=weight_qtype,
                act_qtype=act_qtype,
                tile_size=recipe.effective_group_size,
                act_static_scale=act_static,
                weight_calibration_method=recipe.weight_scale_method,
                act_calibration_method=recipe.effective_act_scale_method,
            ),
            recipe.exclude_modules,
        ),
        stochastic_rounding=stochastic_rounding,
    )


def _quantize_deformable_regular_convs(
    model: nnx.Module,
    recipe: QuantRecipe,
    scale_dtype: jnp.dtype,
) -> None:
    """Quantize ``DeformableConv2d.regular_conv.kernel`` leaves analytically in place.

    ``DeformableConv2d`` gathers bilinear samples and contracts ``regular_conv.kernel`` directly
    rather than calling ``regular_conv.__call__``, so we apply the same analytical ``QArray``
    rule to any matching ``regular_conv`` not covered by ``recipe.exclude_modules``.
    """
    if recipe.execution is QuantExecution.SIMULATED:
        return
    include_re = re.compile(f"^(?:{recipe.module_path})$")
    exclude_res = tuple(re.compile(f"^(?:{pat})$") for pat in recipe.exclude_modules)
    weight_qtype, _ = _scheme_qtypes(recipe.scheme)
    raw_tile = recipe.effective_group_size

    for path, mod in nnx.iter_modules(model):
        if not isinstance(mod, DeformableConv2d):
            continue
        reg_path = "/".join([*(str(p) for p in path), "regular_conv"])
        if not include_re.fullmatch(reg_path):
            continue
        if any(ex.fullmatch(reg_path) for ex in exclude_res):
            continue
        k_val = mod.regular_conv.kernel[...]
        if not isinstance(k_val, jax.Array) or not jnp.issubdtype(k_val.dtype, jnp.floating):
            continue
        # HWIO layout: out_axis=3, contracting in_axis=2
        eff_tile = _resolve_divisor_tile(k_val.shape[2], raw_tile)
        tiled_axes = {2: eff_tile} if eff_tile is not None else {}
        how = qarray.HowToQuantize(
            qtype=weight_qtype,
            channelwise_axes=[3],
            tiled_axes=tiled_axes,
            calibration_method=recipe.weight_scale_method,
        )
        q_arr = qarray.quantize(k_val.astype(jnp.float32), how)
        if jnp.dtype(q_arr.scale.dtype) != scale_dtype:
            q_arr = dataclasses.replace(q_arr, scale=q_arr.scale.astype(scale_dtype))
        unboxed = _make_with_aux(q_arr, how)
        param = mod.regular_conv.kernel
        boxed = jax.tree.map(
            lambda leaf, p=param: flax_util.update_boxed(p, value=leaf),
            unboxed,
        )
        mod.regular_conv.kernel = boxed  # type: ignore[assignment]


def _cast_remaining_fp_weights(model: nnx.Module, target_dtype: jnp.dtype) -> None:
    """Cast unquantized biases and excluded Conv/Linear kernels to ``target_dtype`` in place."""
    if target_dtype == jnp.dtype(jnp.float32):
        return
    graphdef, state = nnx.split(model)
    rebuilt: list[tuple[tuple[Any, ...], Any]] = []
    for path, val in nnx.to_flat_state(state):
        str_segs = tuple(str(seg) for seg in path)
        is_norm = any(seg in _NORM_SEGMENTS or seg.startswith("bn") for seg in str_segs)
        is_rel_pos = any("relative_position_bias_table" in seg for seg in str_segs)
        is_qvalue = str_segs[-1] in {"qvalue", "zero_point"}
        if not is_norm and not is_rel_pos and not is_qvalue and isinstance(val, nnx.Variable):
            inner = val.get_value()
            if (
                isinstance(inner, jax.Array)
                and jnp.issubdtype(inner.dtype, jnp.floating)
                and jnp.dtype(inner.dtype).itemsize >= 2
            ):
                val = val.replace(value=inner.astype(target_dtype))
        rebuilt.append((path, val))
    nnx.update(model, nnx.from_flat_state(rebuilt))
    del graphdef


def _forward_logits(model: nnx.Module, x: jax.Array) -> jax.Array:
    out = model(x, train=False) if isinstance(model, BiRefNet) else model(x)  # type: ignore[operator]
    if isinstance(out, BiRefNetOutput):
        return out.preds[-1]
    return out


_DEFAULT_PTQ_RECIPE: QuantRecipe = QuantRecipe.birefnet_safe()
_DEFAULT_QAT_RECIPE: QuantRecipe = QuantRecipe.w8a8_int8(fold_bn=False)


def quantize_model[M: nnx.Module](
    model: M,
    recipe: QuantRecipe = _DEFAULT_PTQ_RECIPE,
    sample_input: jax.Array | None = None,
    *,
    inplace: bool = False,
) -> M:
    """Quantize an NNX model logically without training or calibration data.

    Derives all weight quantization scales and codebooks analytically from the model's weight
    tensors (folding eval ``BatchNorm`` layers in exact ``float32`` first when
    ``recipe.fold_bn=True``). Uses a tiny ``(1, 64, 64, 3)`` zero shape trigger for
    :class:`BiRefNet` models so quantizing a high-resolution model never allocates high-resolution
    intermediate activations or inspects sample data values.

    Args:
        model: Source Flax NNX module to quantize.
        recipe: Frozen :class:`QuantRecipe` controlling scheme, grouping, BN folding, and
            sensitive-layer exclusions.
        sample_input: Optional dummy tensor specifying target device/dtype for arbitrary custom
            NNX modules. Ignored for data values; omitted (``None``) by default.
        inplace: When ``False`` (default), ``model`` is cloned first so the caller's instance is
            never mutated. When ``True``, ``BatchNorm`` folding runs in place before wrapping to
            minimize peak host/device memory during model loading.

    Returns:
        A quantized NNX module storing compressed ``QArray`` parameters (in ``AUTO``/``INTEGER``
        modes) ready for inference or export.

    Raises:
        UnsupportedQuantizationError: If ``recipe.execution`` requests strict native integer
            kernels unavailable for the selected scheme or active hardware backend.
    """
    platform = _detect_platform(sample_input, model)
    device, compute_dtype = _detect_device_and_dtype(sample_input, model)
    provider = _build_ptq_provider(recipe, platform, compute_dtype)

    base = model if inplace else nnx.clone(model)
    for _, mod in nnx.iter_modules(base):
        if hasattr(mod, "_birefnet_boxed_fusion"):
            cast("Any", mod)._birefnet_boxed_fusion = False
    if recipe.fold_bn:
        base = fold_eval_batch_norms(base, inplace=True)

    if isinstance(base, BiRefNet):
        trace_dtype = base.config.precision.to_dtype()
        trace_input = jax.device_put(
            jnp.zeros((1, _DUMMY_TRACE_HW[0], _DUMMY_TRACE_HW[1], 3), dtype=trace_dtype),
            device,
        )
    elif sample_input is not None:
        trace_input = jnp.zeros_like(sample_input)
    else:
        trace_input = jax.device_put(
            jnp.zeros((1, _DUMMY_TRACE_HW[0], _DUMMY_TRACE_HW[1], 3), dtype=compute_dtype),
            device,
        )

    q_model = cast("M", qwix.quantize_model(base, provider, trace_input))
    _quantize_deformable_regular_convs(q_model, recipe, compute_dtype)
    if isinstance(q_model, BiRefNet) and q_model.config.precision is not Precision.FLOAT32:
        _cast_remaining_fp_weights(q_model, q_model.config.precision.to_dtype())
    if isinstance(provider, _AnalyticalPtqProvider) and (
        recipe.scheme.is_weight_only or provider._gpu_act_dequant_fallback
    ):
        for _, mod in nnx.iter_modules(q_model):
            if isinstance(mod, nnx.Conv):
                cast("Any", mod)._birefnet_boxed_fusion = True
    q_model.set_attributes(disable_quant_stats_update=True)
    return q_model


def qat_model[M: nnx.Module](
    model: M,
    recipe: QuantRecipe = _DEFAULT_QAT_RECIPE,
    sample_input: jax.Array | None = None,
    *,
    stochastic_rounding: bool = False,
    seed: int = 0,
) -> M:
    """Wrap an NNX model for Quantization-Aware Training (QAT) with straight-through gradients.

    The input ``model`` is cloned prior to wrapping so its parameters and ``BatchNorm`` layers
    remain unmodified. When ``stochastic_rounding=True``, enables training-only unbiased uniform
    stochastic rounding across integer and FP8 fake-quantized ops (toggleable back to
    deterministic RTN for evaluation via ``q_mod.set_attributes(birefnet_sr_enabled=False)``).

    Args:
        model: Source Flax NNX module.
        recipe: Frozen :class:`QuantRecipe` selecting the target quantization scheme and exclusions.
        sample_input: Optional shape-trigger input array (defaults to a ``64x64`` zero tensor).
        stochastic_rounding: Whether to apply unbiased uniform stochastic rounding during QAT
            forward passes instead of deterministic round-to-nearest. Defaults to ``False``.
        seed: Deterministic PRNG seed for the ``stochastic_rounding`` NNX RNG stream.

    Returns:
        A new QAT-enabled NNX module suitable for gradient-based fine-tuning.
    """
    device, compute_dtype = _detect_device_and_dtype(sample_input, model)
    provider = _build_qat_provider(recipe, stochastic_rounding=stochastic_rounding)
    cloned = nnx.clone(model)
    trace_input = (
        jnp.zeros_like(sample_input)
        if sample_input is not None
        else jax.device_put(
            jnp.zeros((1, _DUMMY_TRACE_HW[0], _DUMMY_TRACE_HW[1], 3), dtype=compute_dtype),
            device,
        )
    )
    q_mod = cast("M", qwix.quantize_model(cloned, provider, trace_input))
    if stochastic_rounding:
        sr_rngs = nnx.Rngs(stochastic_rounding=seed)
        for _, submod in nnx.iter_modules(q_mod):
            cast("Any", submod).qwix_rngs = nnx.data(sr_rngs)
            cast("Any", submod).birefnet_sr_enabled = True
    return q_mod


def evaluate_quantization_quality(
    fp_model: nnx.Module,
    q_model: nnx.Module,
    eval_inputs: Sequence[jax.Array],
    *,
    threshold: float = 0.5,
) -> QuantizationEvalReport:
    """Compare sigmoid mask outputs of a full-precision model and a quantized model.

    Args:
        fp_model: Reference full-precision Flax NNX model.
        q_model: Quantized Flax NNX model to evaluate against ``fp_model``.
        eval_inputs: Non-empty sequence of input batches ``(B, H, W, 3)`` (or unbatched tensors).
        threshold: Probability threshold in ``(0, 1)`` for binary mask IoU computation.

    Returns:
        :class:`QuantizationEvalReport` summarizing MAE, max absolute difference, and mask IoU.

    Raises:
        ValueError: If ``eval_inputs`` is empty or ``threshold`` is outside ``(0, 1)``.
    """
    if not eval_inputs:
        msg = "eval_inputs must contain at least one input array."
        raise ValueError(msg)
    if not (0.0 < threshold < 1.0):
        msg = f"threshold must be in (0, 1), got {threshold}."
        raise ValueError(msg)

    fp_graphdef, fp_state = nnx.split(fp_model)
    q_graphdef, q_state = nnx.split(q_model)

    @jax.jit
    def _eval_fp_probs(st: nnx.State, x: jax.Array) -> jax.Array:
        m = nnx.merge(fp_graphdef, st)
        logits = _forward_logits(m, x)
        return jax.nn.sigmoid(logits.astype(jnp.float32))

    @jax.jit
    def _eval_q_probs(st: nnx.State, x: jax.Array) -> jax.Array:
        m = nnx.merge(q_graphdef, st)
        logits = _forward_logits(m, x)
        return jax.nn.sigmoid(logits.astype(jnp.float32))

    total_samples = 0
    total_abs_err = 0.0
    total_elements = 0
    max_abs_diff = 0.0
    iou_sum = 0.0

    for x in eval_inputs:
        fp_probs = np.asarray(_eval_fp_probs(fp_state, x), dtype=np.float32)
        q_probs = np.asarray(_eval_q_probs(q_state, x), dtype=np.float32)
        if fp_probs.shape != q_probs.shape:
            msg = (
                f"Output shape mismatch between fp_model {fp_probs.shape} "
                f"and q_model {q_probs.shape}."
            )
            raise ValueError(msg)

        if fp_probs.ndim == 0:
            fp_batched = fp_probs.reshape(1, 1)
            q_batched = q_probs.reshape(1, 1)
        elif fp_probs.ndim == 1:
            fp_batched = fp_probs.reshape(1, -1)
            q_batched = q_probs.reshape(1, -1)
        else:
            fp_batched = fp_probs
            q_batched = q_probs

        diff = np.abs(fp_batched - q_batched)
        total_abs_err += float(np.sum(diff, dtype=np.float64))
        total_elements += diff.size
        batch_max = float(np.max(diff))
        if batch_max > max_abs_diff:
            max_abs_diff = batch_max

        fp_bin = fp_batched >= threshold
        q_bin = q_batched >= threshold
        for idx in range(fp_batched.shape[0]):
            inter = int(np.sum(fp_bin[idx] & q_bin[idx]))
            union = int(np.sum(fp_bin[idx] | q_bin[idx]))
            iou_sum += 1.0 if union == 0 else float(inter) / float(union)
            total_samples += 1

    mae = total_abs_err / float(total_elements) if total_elements > 0 else 0.0
    mean_iou = iou_sum / float(total_samples) if total_samples > 0 else 1.0
    return QuantizationEvalReport(
        num_samples=total_samples,
        mae=mae,
        max_abs_diff=max_abs_diff,
        mask_iou=mean_iou,
    )
