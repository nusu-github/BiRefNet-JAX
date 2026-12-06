"""Qwix quantization recipes, StableHLO/PJRT export, and XLA profiling utilities.

Canonical import path: ``birefnet_jax.quantize``.
"""

from birefnet_jax.quantize._export import (
    PjrtBundleMetadata,
    export_pjrt_bundle,
    export_stablehlo,
    load_exported,
    save_exported,
)
from birefnet_jax.quantize._profile import (
    BenchmarkResult,
    benchmark_model,
    enable_compilation_cache,
    trace_to,
)
from birefnet_jax.quantize._recipes import (
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    UnsupportedQuantizationError,
    qat_model,
    quantize_model,
)

__all__ = [
    "BenchmarkResult",
    "PjrtBundleMetadata",
    "QuantExecution",
    "QuantRecipe",
    "QuantScheme",
    "UnsupportedQuantizationError",
    "benchmark_model",
    "enable_compilation_cache",
    "export_pjrt_bundle",
    "export_stablehlo",
    "load_exported",
    "qat_model",
    "quantize_model",
    "save_exported",
    "trace_to",
]
