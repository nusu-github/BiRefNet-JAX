"""Non-intrusive Qwix PTQ and QAT recipes for Flax NNX BiRefNet models."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import qwix
from flax import nnx

from birefnet_jax.models import BiRefNet, BiRefNetOutput

_BIREFNET_SAFE_EXCLUDE_MODULES: tuple[str, ...] = (
    r"(?:^|.*/)patch_embed(?:s/0)?(?:/.*|$)",
    r"(?:^|.*/)conv_out1(?:/.*|$)",
)


class QuantScheme(StrEnum):
    """Supported weight and activation quantization formats."""

    W8A8_INT8 = "w8a8_int8"
    W8_INT8 = "w8_int8"
    W8A8_FP8 = "w8a8_fp8"


class QuantExecution(StrEnum):
    """Execution mode for quantized kernels.

    - ``AUTO``: Use hardware-native integer/FP8 kernels when supported by the target backend, and
      automatically fall back to simulated fake-quantization where cuDNN/XLA lacks lowering (for
      example, Turing/Ampere GPU ``s8`` convolutions with non-multiple-of-4 input channels).
    - ``INTEGER``: Require native quantized kernels via ``qwix.PtqProvider``; raises
      :class:`UnsupportedQuantizationError` if the target backend cannot lower the scheme.
    - ``SIMULATED``: Force simulated fake-quantization via ``qwix.OdmlQatProvider`` /
      ``qwix.QtProvider``.
    """

    AUTO = "auto"
    INTEGER = "integer"
    SIMULATED = "simulated"


class UnsupportedQuantizationError(RuntimeError):
    """Raised when a quantization scheme and execution mode are unsupported on the active device."""


@dataclass(frozen=True, slots=True)
class QuantRecipe:
    """Immutable quantization recipe specifying precision, execution mode, and exclusions.

    Attributes:
        scheme: Target weight/activation quantization format.
        execution: Native vs simulated kernel execution strategy.
        module_path: Full-match regular expression selecting candidate NNX module paths.
        weight_calibration_method: Qwix weight range calibration method (e.g. ``"absmax"``).
        act_calibration_method: Qwix activation calibration method, or ``None`` for weight-only.
        exclude_modules: Tuple of full-match regular expressions identifying module paths to keep
            in full floating point. Excluded rules are prepended ahead of the main quantization
            rule so Qwix's first-match lookup bypasses quantization for matching submodules.
    """

    scheme: QuantScheme = QuantScheme.W8A8_INT8
    execution: QuantExecution = QuantExecution.AUTO
    module_path: str = ".*"
    weight_calibration_method: str = "absmax"
    act_calibration_method: str | None = "absmax"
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

    @classmethod
    def w8a8_int8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        exclude_modules: tuple[str, ...] = (),
    ) -> "QuantRecipe":
        """INT8 weights and INT8 activations recipe."""
        return cls(
            scheme=QuantScheme.W8A8_INT8,
            execution=execution,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def w8_int8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        exclude_modules: tuple[str, ...] = (),
    ) -> "QuantRecipe":
        """Weight-only INT8 recipe with floating-point activations."""
        return cls(
            scheme=QuantScheme.W8_INT8,
            execution=execution,
            act_calibration_method=None,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def w8a8_fp8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        exclude_modules: tuple[str, ...] = (),
    ) -> "QuantRecipe":
        """FP8 (E4M3FN) weights and activations recipe."""
        return cls(
            scheme=QuantScheme.W8A8_FP8,
            execution=execution,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def birefnet_safe(
        cls,
        scheme: QuantScheme = QuantScheme.W8A8_INT8,
        execution: QuantExecution = QuantExecution.AUTO,
    ) -> "QuantRecipe":
        """Quantization recipe keeping BiRefNet's sensitive I/O layers in full precision.

        Excludes the RGB input patch embedding (``patch_embed`` on Swin and ``patch_embeds/0`` on
        PVTv2) and the final prediction head (``conv_out1``) while quantizing the encoder/decoder
        body layers.
        """
        act_cal = None if scheme is QuantScheme.W8_INT8 else "absmax"
        return cls(
            scheme=scheme,
            execution=execution,
            act_calibration_method=act_cal,
            exclude_modules=_BIREFNET_SAFE_EXCLUDE_MODULES,
        )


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


def _detect_platform(sample_input: jax.Array) -> str:
    device = getattr(sample_input, "device", None)
    platform = getattr(device, "platform", None)
    if isinstance(platform, str):
        return platform.lower()
    return jax.devices()[0].platform.lower()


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


def _build_ptq_provider(recipe: QuantRecipe, platform: str) -> qwix.QuantizationProvider:
    if recipe.scheme is QuantScheme.W8A8_FP8:
        if recipe.execution is QuantExecution.SIMULATED:
            return qwix.QtProvider(
                _with_qt_exclusions(
                    qwix.QtRule(
                        module_path=recipe.module_path,
                        weight_qtype=jnp.float8_e4m3fn,
                        act_qtype=jnp.float8_e4m3fn,
                        weight_calibration_method=recipe.weight_calibration_method,
                        act_calibration_method=recipe.act_calibration_method,
                    ),
                    recipe.exclude_modules,
                )
            )
        return qwix.PtqProvider(
            _with_quant_exclusions(
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.float8_e4m3fn,
                    act_qtype=jnp.float8_e4m3fn,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                ),
                recipe.exclude_modules,
            )
        )

    if recipe.scheme is QuantScheme.W8_INT8:
        if recipe.execution is QuantExecution.INTEGER:
            msg = (
                "W8_INT8 weight-only quantization with execution='integer' is unsupported for "
                "convolutional models in Qwix PtqProvider (conv_general_dilated requires matching "
                "weight_qtype and act_qtype). Use execution='auto' or execution='simulated'."
            )
            raise UnsupportedQuantizationError(msg)
        return qwix.QtProvider(
            _with_qt_exclusions(
                qwix.QtRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                ),
                recipe.exclude_modules,
            )
        )

    # QuantScheme.W8A8_INT8
    int8_rules = _with_quant_exclusions(
        qwix.QuantizationRule(
            module_path=recipe.module_path,
            weight_qtype=jnp.int8,
            act_qtype=jnp.int8,
            weight_calibration_method=recipe.weight_calibration_method,
            act_calibration_method=recipe.act_calibration_method,
        ),
        recipe.exclude_modules,
    )
    if recipe.execution is QuantExecution.SIMULATED:
        return qwix.OdmlQatProvider(int8_rules)

    is_gpu = platform in {"gpu", "cuda"}
    if is_gpu:
        if recipe.execution is QuantExecution.INTEGER:
            msg = (
                "W8A8_INT8 with execution='integer' cannot be lowered to cuDNN integer "
                "convolutions on GPU when convolutional channels are not multiples of 4 (such as "
                "RGB 3-channel input stems). Use execution='auto' or execution='simulated' on GPU, "
                "or run integer PTQ on CPU."
            )
            raise UnsupportedQuantizationError(msg)
        # AUTO on GPU: fall back cleanly to fake-quantized W8A8 INT8 via OdmlQatProvider.
        return qwix.OdmlQatProvider(int8_rules)

    return qwix.PtqProvider(int8_rules)


def _build_qat_provider(recipe: QuantRecipe) -> qwix.QuantizationProvider:
    if recipe.scheme is QuantScheme.W8A8_INT8:
        return qwix.OdmlQatProvider(
            _with_quant_exclusions(
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    act_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                ),
                recipe.exclude_modules,
            )
        )
    if recipe.scheme is QuantScheme.W8_INT8:
        return qwix.QtProvider(
            _with_qt_exclusions(
                qwix.QtRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                ),
                recipe.exclude_modules,
            )
        )
    return qwix.QtProvider(
        _with_qt_exclusions(
            qwix.QtRule(
                module_path=recipe.module_path,
                weight_qtype=jnp.float8_e4m3fn,
                act_qtype=jnp.float8_e4m3fn,
                weight_calibration_method=recipe.weight_calibration_method,
                act_calibration_method=recipe.act_calibration_method,
            ),
            recipe.exclude_modules,
        )
    )


def _forward_logits(model: nnx.Module, x: jax.Array) -> jax.Array:
    out = model(x, train=False) if isinstance(model, BiRefNet) else model(x)  # type: ignore[operator]
    if isinstance(out, BiRefNetOutput):
        return out.preds[-1]
    return out


def quantize_model[M: nnx.Module](
    model: M,
    recipe: QuantRecipe,
    sample_input: jax.Array,
    *,
    calibration_inputs: Sequence[jax.Array] = (),
) -> M:
    """Apply non-intrusive post-training quantization to an NNX model using Qwix.

    The input ``model`` is cloned prior to quantization so its parameters and state remain
    unmodified. When ``calibration_inputs`` is provided, calibration forward passes are executed
    over every sample to accumulate static activation statistics, after which ``quant_stats``
    updates are frozen for deterministic inference.

    Args:
        model: Source Flax NNX module to quantize.
        recipe: Frozen :class:`QuantRecipe` controlling scheme, execution backend, and exclusions.
        sample_input: Representative input array used to trace and initialize quantized ops.
        calibration_inputs: Optional sequence of representative input batches for activation
            calibration after initialization.

    Returns:
        A new quantized NNX module ready for inference.

    Raises:
        UnsupportedQuantizationError: If ``recipe.execution`` requires native kernels unavailable
            on the active accelerator.
    """
    platform = _detect_platform(sample_input)
    provider = _build_ptq_provider(recipe, platform)
    cloned = nnx.clone(model)
    q_model = cast("M", qwix.quantize_model(cloned, provider, sample_input))

    if calibration_inputs:

        @nnx.jit
        def _calibrate_step(m: nnx.Module, x: jax.Array) -> jax.Array:
            return _forward_logits(m, x)

        for cal_x in calibration_inputs:
            jax.block_until_ready(_calibrate_step(q_model, cal_x))
        q_model.set_attributes(disable_quant_stats_update=True)

    return q_model


def qat_model[M: nnx.Module](
    model: M,
    recipe: QuantRecipe,
    sample_input: jax.Array,
) -> M:
    """Wrap an NNX model for Quantization-Aware Training (QAT) with straight-through gradients.

    The input ``model`` is cloned prior to wrapping so its parameters and state remain unmodified.

    Args:
        model: Source Flax NNX module.
        recipe: Frozen :class:`QuantRecipe` selecting the target quantization scheme and exclusions.
        sample_input: Representative input array used to trace QAT interception points.

    Returns:
        A new QAT-enabled NNX module suitable for gradient-based fine-tuning.
    """
    provider = _build_qat_provider(recipe)
    cloned = nnx.clone(model)
    return cast("M", qwix.quantize_model(cloned, provider, sample_input))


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

    @nnx.jit
    def _eval_probs(m: nnx.Module, x: jax.Array) -> jax.Array:
        logits = _forward_logits(m, x)
        return jax.nn.sigmoid(logits.astype(jnp.float32))

    total_samples = 0
    total_abs_err = 0.0
    total_elements = 0
    max_abs_diff = 0.0
    iou_sum = 0.0

    for x in eval_inputs:
        fp_probs = np.asarray(_eval_probs(fp_model, x), dtype=np.float32)
        q_probs = np.asarray(_eval_probs(q_model, x), dtype=np.float32)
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
