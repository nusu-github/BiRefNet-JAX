"""Qwix quantization recipes, StableHLO/Orbax/PJRT export, and XLA profiling utilities.

Canonical import path: ``birefnet_jax.quantize``.
"""

from birefnet_jax.quantize._export import (
    IreeBundleMetadata,
    LitertBundleMetadata,
    OrbaxServingMetadata,
    PjrtBundleMetadata,
    StablehloBundleMetadata,
    export_iree_bundle,
    export_litert_bundle,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    export_stablehlo_bundle,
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
    ModelMemoryReport,
    QuantExecution,
    QuantizationEvalReport,
    QuantRecipe,
    QuantScheme,
    UnsupportedQuantizationError,
    estimate_model_bytes,
    evaluate_quantization_quality,
    qat_model,
    quantize_model,
)

__all__ = [
    "BenchmarkResult",
    "IreeBundleMetadata",
    "LitertBundleMetadata",
    "ModelMemoryReport",
    "OrbaxServingMetadata",
    "PjrtBundleMetadata",
    "QuantExecution",
    "QuantRecipe",
    "QuantScheme",
    "QuantizationEvalReport",
    "StablehloBundleMetadata",
    "UnsupportedQuantizationError",
    "benchmark_model",
    "enable_compilation_cache",
    "estimate_model_bytes",
    "evaluate_quantization_quality",
    "export_iree_bundle",
    "export_litert_bundle",
    "export_orbax_serving_bundle",
    "export_pjrt_bundle",
    "export_stablehlo",
    "export_stablehlo_bundle",
    "extract_serving_state",
    "load_exported",
    "load_orbax_serving_bundle",
    "qat_model",
    "quantize_model",
    "save_exported",
    "trace_to",
]
