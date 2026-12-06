"""Example: Quantize, benchmark, and export BiRefNet-JAX to StableHLO and raw PJRT bundles.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python examples/quantize_and_export.py \
        --output-dir artifacts/birefnet_export --height 512 --width 512
"""

import argparse
from pathlib import Path

import jax.numpy as jnp

from birefnet_jax.quantize import (
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    benchmark_model,
    enable_compilation_cache,
    export_pjrt_bundle,
    export_stablehlo,
    quantize_model,
    save_exported,
)
from birefnet_jax.types import Precision
from birefnet_jax.weights import load_pretrained


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and export a pretrained BiRefNet model.")
    parser.add_argument("--model", default="BiRefNet_lite", type=str, help="Pretrained model name.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Export output directory.")
    parser.add_argument("--height", default=512, type=int, help="Static export height.")
    parser.add_argument("--width", default=512, type=int, help="Static export width.")
    parser.add_argument(
        "--scheme",
        default=QuantScheme.W8A8_INT8.value,
        choices=tuple(s.value for s in QuantScheme),
        help="Qwix quantization scheme.",
    )
    parser.add_argument(
        "--precision",
        default=Precision.FLOAT32.value,
        choices=tuple(p.value for p in Precision),
        help="Base compute precision.",
    )
    args = parser.parse_args()

    enable_compilation_cache()
    precision = Precision(args.precision)
    dtype = precision.to_dtype()

    model = load_pretrained(args.model, precision=precision)
    sample = jnp.zeros((1, args.height, args.width, 3), dtype=dtype)

    recipe = QuantRecipe(scheme=QuantScheme(args.scheme), execution=QuantExecution.AUTO)
    q_model = quantize_model(model, recipe, sample)

    base_bench = benchmark_model(model, sample, warmup=2, runs=5)
    q_bench = benchmark_model(q_model, sample, warmup=2, runs=5)
    print(f"Baseline:  {base_bench.mean_ms:.2f} ms ({base_bench.throughput_fps:.2f} FPS)")
    print(f"Quantized: {q_bench.mean_ms:.2f} ms ({q_bench.throughput_fps:.2f} FPS)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    exported = export_stablehlo(model, height=args.height, width=args.width, dtype=dtype)
    stablehlo_path = save_exported(exported, args.output_dir / f"{args.model}.stablehlo")
    print(f"Saved StableHLO artifact -> {stablehlo_path}")

    pjrt_meta = export_pjrt_bundle(
        model,
        args.output_dir / f"{args.model}_pjrt",
        height=args.height,
        width=args.width,
        dtype=dtype,
        model_name=args.model,
    )
    print(f"Saved PJRT bundle -> {args.output_dir / f'{args.model}_pjrt'} ({pjrt_meta})")


if __name__ == "__main__":
    main()
