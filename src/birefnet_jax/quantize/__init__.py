"""Qwix quantization recipes, StableHLO/Orbax/PJRT export, and XLA profiling utilities.

Canonical import path: ``birefnet_jax.quantize``.
"""

from birefnet_jax.quantize._export import (
    OrbaxServingMetadata,
    PjrtBundleMetadata,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    extract_serving_state,
    load_exported,
    load_orbax_serving_bundle,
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
    QuantizationEvalReport,
    QuantRecipe,
    QuantScheme,
    UnsupportedQuantizationError,
    evaluate_quantization_quality,
    qat_model,
    quantize_model,
)

__all__ = [
    "BenchmarkResult",
    "OrbaxServingMetadata",
    "PjrtBundleMetadata",
    "QuantExecution",
    "QuantRecipe",
    "QuantScheme",
    "QuantizationEvalReport",
    "UnsupportedQuantizationError",
    "benchmark_model",
    "enable_compilation_cache",
    "evaluate_quantization_quality",
    "export_orbax_serving_bundle",
    "export_pjrt_bundle",
    "export_stablehlo",
    "extract_serving_state",
    "load_exported",
    "load_orbax_serving_bundle",
    "qat_model",
    "quantize_model",
    "save_exported",
    "trace_to",
]
