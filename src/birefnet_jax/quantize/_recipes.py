"""Non-intrusive Qwix PTQ and QAT recipes for Flax NNX BiRefNet models."""

from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import jax
import jax.numpy as jnp
import qwix
from flax import nnx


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
    """Immutable quantization recipe specifying precision, execution mode, and calibration."""

    scheme: QuantScheme = QuantScheme.W8A8_INT8
    execution: QuantExecution = QuantExecution.AUTO
    module_path: str = ".*"
    weight_calibration_method: str = "absmax"
    act_calibration_method: str | None = "absmax"

    @classmethod
    def w8a8_int8(cls, *, execution: QuantExecution = QuantExecution.AUTO) -> "QuantRecipe":
        """INT8 weights and INT8 activations recipe."""
        return cls(scheme=QuantScheme.W8A8_INT8, execution=execution)

    @classmethod
    def w8_int8(cls, *, execution: QuantExecution = QuantExecution.AUTO) -> "QuantRecipe":
        """Weight-only INT8 recipe with floating-point activations."""
        return cls(scheme=QuantScheme.W8_INT8, execution=execution, act_calibration_method=None)

    @classmethod
    def w8a8_fp8(cls, *, execution: QuantExecution = QuantExecution.AUTO) -> "QuantRecipe":
        """FP8 (E4M3FN) weights and activations recipe."""
        return cls(scheme=QuantScheme.W8A8_FP8, execution=execution)


def _detect_platform(sample_input: jax.Array) -> str:
    device = getattr(sample_input, "device", None)
    platform = getattr(device, "platform", None)
    if isinstance(platform, str):
        return platform.lower()
    return jax.devices()[0].platform.lower()


def _build_ptq_provider(recipe: QuantRecipe, platform: str) -> qwix.QuantizationProvider:
    if recipe.scheme is QuantScheme.W8A8_FP8:
        if recipe.execution is QuantExecution.SIMULATED:
            return qwix.QtProvider(
                [
                    qwix.QtRule(
                        module_path=recipe.module_path,
                        weight_qtype=jnp.float8_e4m3fn,
                        act_qtype=jnp.float8_e4m3fn,
                        weight_calibration_method=recipe.weight_calibration_method,
                        act_calibration_method=recipe.act_calibration_method,
                    )
                ]
            )
        return qwix.PtqProvider(
            [
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.float8_e4m3fn,
                    act_qtype=jnp.float8_e4m3fn,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                )
            ]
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
            [
                qwix.QtRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                )
            ]
        )

    # QuantScheme.W8A8_INT8
    if recipe.execution is QuantExecution.SIMULATED:
        return qwix.OdmlQatProvider(
            [
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    act_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                )
            ]
        )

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
        return qwix.OdmlQatProvider(
            [
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    act_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                )
            ]
        )

    return qwix.PtqProvider(
        [
            qwix.QuantizationRule(
                module_path=recipe.module_path,
                weight_qtype=jnp.int8,
                act_qtype=jnp.int8,
                weight_calibration_method=recipe.weight_calibration_method,
                act_calibration_method=recipe.act_calibration_method,
            )
        ]
    )


def _build_qat_provider(recipe: QuantRecipe) -> qwix.QuantizationProvider:
    if recipe.scheme is QuantScheme.W8A8_INT8:
        return qwix.OdmlQatProvider(
            [
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    act_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                )
            ]
        )
    if recipe.scheme is QuantScheme.W8_INT8:
        return qwix.QtProvider(
            [
                qwix.QtRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                )
            ]
        )
    return qwix.QtProvider(
        [
            qwix.QtRule(
                module_path=recipe.module_path,
                weight_qtype=jnp.float8_e4m3fn,
                act_qtype=jnp.float8_e4m3fn,
                weight_calibration_method=recipe.weight_calibration_method,
                act_calibration_method=recipe.act_calibration_method,
            )
        ]
    )


def quantize_model[M: nnx.Module](
    model: M,
    recipe: QuantRecipe,
    sample_input: jax.Array,
) -> M:
    """Apply non-intrusive post-training quantization to an NNX model using Qwix.

    The input ``model`` is cloned prior to quantization so its parameters and state remain
    unmodified.

    Args:
        model: Source Flax NNX module to quantize.
        recipe: Frozen :class:`QuantRecipe` controlling scheme and execution backend.
        sample_input: Representative input array used to trace and calibrate quantized ops.

    Returns:
        A new quantized NNX module ready for inference.

    Raises:
        UnsupportedQuantizationError: If ``recipe.execution`` requires native kernels unavailable
            on the active accelerator.
    """
    platform = _detect_platform(sample_input)
    provider = _build_ptq_provider(recipe, platform)
    cloned = nnx.clone(model)
    return cast("M", qwix.quantize_model(cloned, provider, sample_input))


def qat_model[M: nnx.Module](
    model: M,
    recipe: QuantRecipe,
    sample_input: jax.Array,
) -> M:
    """Wrap an NNX model for Quantization-Aware Training (QAT) with straight-through gradients.

    The input ``model`` is cloned prior to wrapping so its parameters and state remain unmodified.

    Args:
        model: Source Flax NNX module.
        recipe: Frozen :class:`QuantRecipe` selecting the target quantization scheme.
        sample_input: Representative input array used to trace QAT interception points.

    Returns:
        A new QAT-enabled NNX module suitable for gradient-based fine-tuning.
    """
    provider = _build_qat_provider(recipe)
    cloned = nnx.clone(model)
    return cast("M", qwix.quantize_model(cloned, provider, sample_input))
