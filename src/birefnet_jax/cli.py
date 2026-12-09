"""Command-line interface for BiRefNet-JAX segmentation, training, quantization, and export."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from PIL import Image

from birefnet_jax.data import DEFAULT_IMAGE_EXTENSIONS
from birefnet_jax.inference import (
    BiRefNetPredictor,
    PredictorConfig,
    apply_alpha_cutout,
    load_image_rgb,
)
from birefnet_jax.models import BiRefNet
from birefnet_jax.models._birefnet import prepare_eval_state
from birefnet_jax.quantize import (
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    benchmark_model,
    estimate_model_bytes,
    evaluate_quantization_quality,
    export_iree_bundle,
    export_litert_bundle,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    export_stablehlo_bundle,
    quantize_model,
    save_exported,
)
from birefnet_jax.types import Precision
from birefnet_jax.weights import (
    PRETRAINED_MODELS,
    load_birefnet_weights,
    load_nnx_safetensors,
    load_pretrained,
    load_pytorch_state_dict,
    load_safetensors_state_dict,
)

_MODEL_CHOICES: tuple[str, ...] = tuple(sorted(PRETRAINED_MODELS))
_PRECISION_CHOICES: tuple[str, ...] = tuple(p.value for p in Precision)
_RECIPE_CHOICES: tuple[str, ...] = tuple(s.value for s in QuantScheme)
_EXECUTION_CHOICES: tuple[str, ...] = tuple(e.value for e in QuantExecution)
_DEFAULT_PLATFORMS = "cpu,cuda,tpu"


def _parse_positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        msg = f"Expected a positive integer, got {value}."
        raise argparse.ArgumentTypeError(msg)
    return value


def _parse_size(raw: str) -> tuple[int, int]:
    cleaned = raw.strip().lower()
    if "x" in cleaned:
        parts = cleaned.split("x")
        if len(parts) != 2:
            msg = f"Invalid --size format {raw!r}; expected 'H' or 'HxW' (e.g. '1024x1024')."
            raise argparse.ArgumentTypeError(msg)
        h, w = int(parts[0]), int(parts[1])
    else:
        h = w = int(cleaned)
    if h <= 0 or w <= 0:
        msg = f"--size dimensions must be positive, got ({h}, {w})."
        raise argparse.ArgumentTypeError(msg)
    return (h, w)


def _active_default_device() -> Any:
    probe = jnp.empty((0,), dtype=jnp.float32)
    devs = probe.devices()
    return next(iter(devs)) if devs else jax.devices()[0]


def _build_cli_quant_recipe(
    scheme_raw: str | None,
    *,
    execution: QuantExecution = QuantExecution.AUTO,
    group_size: int | None = None,
    exclude_io: bool = True,
) -> QuantRecipe | None:
    if scheme_raw is None:
        return None
    scheme = QuantScheme(scheme_raw)
    if exclude_io:
        return QuantRecipe.birefnet_safe(
            scheme=scheme,
            execution=execution,
            group_size=group_size,
        )
    return QuantRecipe(
        scheme=scheme,
        execution=execution,
        group_size=group_size,
        act_scale_method=None if scheme.is_weight_only else "absmax",
    )


def _load_model(
    model_name: str,
    *,
    weights: str | None,
    precision: Precision,
    quantize: QuantRecipe | None = None,
    eval_mode: bool = False,
) -> BiRefNet:
    if model_name not in PRETRAINED_MODELS:
        known = ", ".join(_MODEL_CHOICES)
        msg = f"Unknown model {model_name!r}. Choose one of: {known}."
        raise ValueError(msg)

    if weights is None:
        return load_pretrained(
            model_name,
            precision=precision,
            quantize=quantize,
            eval_mode=eval_mode,
        )

    weights_path = Path(weights)
    if not weights_path.is_file():
        msg = f"Weights file not found: {weights_path}"
        raise FileNotFoundError(msg)

    spec = PRETRAINED_MODELS[model_name]
    target_device = _active_default_device()
    cpu_device = jax.devices("cpu")[0]

    with jax.default_device(cpu_device):
        model = BiRefNet(replace(spec.config, precision=precision), rngs=nnx.Rngs(0))
        if weights_path.suffix.lower() == ".safetensors":
            raw_dict = load_safetensors_state_dict(weights_path)
            if any(k.startswith(("bb.", "decoder.", "squeeze_module.")) for k in raw_dict):
                load_birefnet_weights(model, raw_dict, strict=True)
            else:
                load_nnx_safetensors(model, weights_path)
            del raw_dict
        else:
            raw_dict = load_pytorch_state_dict(weights_path)
            load_birefnet_weights(model, raw_dict, strict=True)
            del raw_dict

        if quantize is not None:
            model = quantize_model(model, quantize, inplace=True)
        elif eval_mode:
            prepare_eval_state(model, fold_bn=True, inplace=True)

    if target_device != cpu_device:
        graphdef, cpu_state = nnx.split(model)
        model = nnx.merge(graphdef, jax.device_put(cpu_state, target_device))
    return model


def _collect_input_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        allowed = frozenset(DEFAULT_IMAGE_EXTENSIONS)
        files = [
            p
            for p in sorted(input_path.iterdir(), key=lambda entry: entry.name)
            if p.is_file() and p.suffix.lower() in allowed
        ]
        if not files:
            msg = f"No supported image files found in directory: {input_path}"
            raise ValueError(msg)
        return files
    msg = f"Input path does not exist: {input_path}"
    raise FileNotFoundError(msg)


def _cmd_segment(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)
    precision = Precision(args.precision)
    quant_recipe = _build_cli_quant_recipe(
        getattr(args, "quantize", None),
        group_size=getattr(args, "group_size", None),
        exclude_io=True,
    )
    model = _load_model(
        args.model,
        weights=args.weights,
        precision=precision,
        quantize=quant_recipe,
        eval_mode=True,
    )

    input_size = (
        args.size if args.size is not None else PRETRAINED_MODELS[args.model].default_resolution
    )
    config = PredictorConfig(
        input_size=input_size,
        precision=precision,
        quantize=quant_recipe,
        refine_foreground=args.refine_foreground,
        enable_cache=not args.no_cache,
    )
    predictor = BiRefNetPredictor(model, config=config, _prepared_inplace=True)
    images = _collect_input_images(input_path)

    save_mask = bool(args.save_mask)
    save_rgba = bool(args.save_rgba) or not save_mask
    is_batch_dir = input_path.is_dir() or len(images) > 1 or (save_mask and save_rgba)
    if is_batch_dir:
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        rgb = load_image_rgb(img_path)
        alpha = predictor.predict_mask(rgb, as_uint8=False)

        if save_mask:
            mask_u8 = (alpha * 255.0).round().clip(0, 255).astype("uint8")
            mask_dest = (
                output_path / f"{img_path.stem}_mask.png"
                if (is_batch_dir or save_rgba)
                else output_path
            )
            Image.fromarray(mask_u8, mode="L").save(mask_dest)

        if save_rgba:
            rgba = apply_alpha_cutout(
                rgb,
                alpha,
                refine_foreground=config.refine_foreground,
                radius=config.foreground_radius,
            )
            rgba_dest = output_path / f"{img_path.stem}_rgba.png" if is_batch_dir else output_path
            Image.fromarray(rgba, mode="RGBA").save(rgba_dest)

    print(f"Segmented {len(images)} image(s) -> {output_path}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from birefnet_jax.training import (
        create_data_parallel_sharding,
        load_train_config,
        train_birefnet,
    )

    train_cfg = load_train_config(args.config)
    if args.pretrained is not None:
        train_cfg = replace(train_cfg, pretrained_weights=args.pretrained)
    if args.steps is not None:
        train_cfg = replace(train_cfg, num_steps=args.steps)
    if args.grad_accum_steps is not None:
        train_cfg = replace(
            train_cfg,
            optimizer=replace(train_cfg.optimizer, grad_accum_steps=args.grad_accum_steps),
        )

    sharding = create_data_parallel_sharding(explicit=not args.no_explicit_sharding)
    result = train_birefnet(train_cfg, sharding=sharding, trace_dir=args.trace_dir)
    print(f"Training completed: {result}")
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    dtype = precision.to_dtype()
    model = _load_model(args.model, weights=args.weights, precision=precision)
    base_mem = estimate_model_bytes(model)

    execution = QuantExecution(args.execution)
    recipe = _build_cli_quant_recipe(
        args.recipe,
        execution=execution,
        group_size=args.group_size,
        exclude_io=bool(args.exclude_io),
    )
    assert recipe is not None

    q_model = quantize_model(model, recipe)
    q_mem = estimate_model_bytes(q_model)
    ratio = (
        float(base_mem.packed_bytes) / float(q_mem.packed_bytes) if q_mem.packed_bytes > 0 else 1.0
    )
    io_note = ", exclude_io=True" if args.exclude_io else ""
    grp_note = (
        f", group_size={recipe.effective_group_size}"
        if recipe.effective_group_size is not None
        else ""
    )
    print(
        f"Quantized {args.model} (data-free) with recipe={recipe.scheme.value} "
        f"({recipe.execution.value}{io_note}{grp_note}): "
        f"memory {base_mem.packed_mib:.2f} MiB -> {q_mem.packed_mib:.2f} MiB ({ratio:.2f}x)."
    )

    if args.eval_quality or args.benchmark:
        sample = jax.random.normal(
            jax.random.key(0),
            (1, args.height, args.width, 3),
            dtype=dtype,
        )
        if args.eval_quality:
            report = evaluate_quantization_quality(model, q_model, [sample])
            print(
                f"Quality ({report.num_samples} synthetic probe(s)): "
                f"MAE={report.mae:.6f}, max_abs_diff={report.max_abs_diff:.6f}, "
                f"mask_IoU={report.mask_iou:.6f}"
            )
        if args.benchmark:
            base_res = benchmark_model(model, sample, warmup=args.warmup, runs=args.runs)
            q_res = benchmark_model(q_model, sample, warmup=args.warmup, runs=args.runs)
            print(
                f"Baseline:  mean={base_res.mean_ms:.2f} ms ({base_res.throughput_fps:.2f} FPS)\n"
                f"Quantized: mean={q_res.mean_ms:.2f} ms ({q_res.throughput_fps:.2f} FPS)"
            )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    quant_recipe = _build_cli_quant_recipe(
        getattr(args, "quantize", None),
        group_size=getattr(args, "group_size", None),
        exclude_io=bool(getattr(args, "exclude_io", True)),
    )
    model = _load_model(
        args.model,
        weights=args.weights,
        precision=precision,
        quantize=quant_recipe,
    )
    dtype = precision.to_dtype()

    if args.format == "stablehlo":
        platforms = tuple(p.strip() for p in args.platforms.split(",") if p.strip())
        exported = export_stablehlo(
            model,
            height=args.height,
            width=args.width,
            dtype=dtype,
            platforms=platforms,
        )
        dest = save_exported(exported, args.output)
        print(f"Exported StableHLO artifact ({dest.stat().st_size} bytes) -> {dest}")
    elif args.format == "orbax":
        platforms = tuple(p.strip() for p in args.platforms.split(",") if p.strip())
        meta = export_orbax_serving_bundle(
            model,
            args.output,
            height=args.height,
            width=args.width,
            dtype=dtype,
            platforms=platforms,
            model_name=args.model,
        )
        print(
            f"Exported Orbax serving bundle (stablehlo={meta.stablehlo_bytes} bytes, "
            f"weights={meta.num_weight_tensors} tensors, platforms={','.join(meta.platforms)}) "
            f"-> {args.output}"
        )
    elif args.format == "vhlo":
        platforms = tuple(p.strip() for p in args.platforms.split(",") if p.strip())
        vhlo_meta = export_stablehlo_bundle(
            model,
            args.output,
            height=args.height,
            width=args.width,
            dtype=dtype,
            platforms=platforms,
            model_name=args.model,
        )
        print(
            f"Exported StableHLO VHLO bundle ({vhlo_meta.bytecode_bytes} bytes, "
            f"platforms={','.join(vhlo_meta.platforms)}) -> {args.output}"
        )
    elif args.format == "litert":
        litert_meta = export_litert_bundle(
            model,
            args.output,
            height=args.height,
            width=args.width,
            dtype=dtype,
            model_name=args.model,
        )
        print(
            f"Exported LiteRT bundle ({litert_meta.model_bytes} bytes, "
            f"signature={litert_meta.signature_name}) -> {args.output}"
        )
    elif args.format == "iree":
        iree_meta = export_iree_bundle(
            model,
            args.output,
            height=args.height,
            width=args.width,
            dtype=dtype,
            target_backend=args.iree_backend,
            target_cpu=args.iree_cpu,
            model_name=args.model,
        )
        print(
            f"Exported IREE bundle ({iree_meta.vmfb_bytes} bytes, "
            f"backend={iree_meta.target_backend}, entry={iree_meta.entry_function}) "
            f"-> {args.output}"
        )
    else:
        meta = export_pjrt_bundle(
            model,
            args.output,
            height=args.height,
            width=args.width,
            dtype=dtype,
            model_name=args.model,
        )
        print(
            f"Exported PJRT bundle ({meta.executable_bytes} bytes, "
            f"const_args={meta.const_args}, stripped_header={meta.stripped_ifrt_header_bytes}B) "
            f"-> {args.output}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``birefnet-jax`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="birefnet-jax",
        description="BiRefNet-JAX high-resolution image segmentation CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # segment
    seg = subparsers.add_parser(
        "segment",
        help="Run BiRefNet segmentation on a single image or directory of images.",
    )
    seg.add_argument("input", type=str, help="Input image file or directory.")
    seg.add_argument("-o", "--output", required=True, type=str, help="Output file or directory.")
    seg.add_argument(
        "--model",
        default="BiRefNet_lite",
        choices=_MODEL_CHOICES,
        help="Pretrained BiRefNet model preset.",
    )
    seg.add_argument("--weights", default=None, type=str, help="Optional local weights path.")
    seg.add_argument(
        "--size",
        default=None,
        type=_parse_size,
        help="Inference resolution as 'H' or 'HxW' (defaults to model preset resolution).",
    )
    seg.add_argument(
        "--precision",
        default=Precision.FLOAT32.value,
        choices=_PRECISION_CHOICES,
        help="Compute precision.",
    )
    seg.add_argument(
        "--quantize",
        default=None,
        choices=_RECIPE_CHOICES,
        help="Optional data-free analytical quantization scheme (e.g. w8_int8, w4_nf4, w4_int4).",
    )
    seg.add_argument(
        "--group-size",
        default=None,
        type=_parse_positive_int,
        help="Optional subchannel weight group size for --quantize (defaults to 64 for 4-bit).",
    )
    seg.add_argument(
        "--refine-foreground",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply fast blur-fusion foreground estimation for RGBA cutouts.",
    )
    seg.add_argument("--save-mask", action="store_true", help="Write grayscale alpha mask PNG.")
    seg.add_argument("--save-rgba", action="store_true", help="Write RGBA cutout PNG.")
    seg.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent XLA compilation cache.",
    )
    seg.set_defaults(handler=_cmd_segment)

    # train
    trn = subparsers.add_parser("train", help="Launch BiRefNet training from a YAML config.")
    trn.add_argument("--config", required=True, type=str, help="Path to YAML training config.")
    trn.add_argument(
        "--pretrained",
        default=None,
        type=str,
        help="Optional local .safetensors or .pth weights path overriding config.",
    )
    trn.add_argument(
        "--steps",
        default=None,
        type=_parse_positive_int,
        help="Optional optimization step count overriding config.num_steps.",
    )
    trn.add_argument(
        "--grad-accum-steps",
        default=None,
        type=_parse_positive_int,
        help="Optional gradient accumulation micro-steps overriding optimizer config.",
    )
    trn.add_argument(
        "--trace-dir",
        default=None,
        type=str,
        help="Optional XProf trace output directory.",
    )
    trn.add_argument(
        "--no-explicit-sharding",
        action="store_true",
        help="Use Auto mesh axis sharding instead of JAX Explicit Sharding.",
    )
    trn.set_defaults(handler=_cmd_train)

    # quantize
    qtz = subparsers.add_parser(
        "quantize",
        help="Apply data-free analytical Qwix quantization, memory audit, and optional benchmark.",
    )
    qtz.add_argument(
        "--model",
        default="BiRefNet_lite",
        choices=_MODEL_CHOICES,
        help="Pretrained BiRefNet model preset.",
    )
    qtz.add_argument("--weights", default=None, type=str, help="Optional local weights path.")
    qtz.add_argument(
        "--recipe",
        default=QuantScheme.W8_INT8.value,
        choices=_RECIPE_CHOICES,
        help="Data-free quantization scheme.",
    )
    qtz.add_argument(
        "--execution",
        default=QuantExecution.AUTO.value,
        choices=_EXECUTION_CHOICES,
        help="Quantized execution mode.",
    )
    qtz.add_argument(
        "--group-size",
        default=None,
        type=_parse_positive_int,
        help="Optional subchannel contracting group size (defaults to 64 for 4-bit schemes).",
    )
    qtz.add_argument("--height", default=1024, type=_parse_positive_int, help="Probe/bench height.")
    qtz.add_argument("--width", default=1024, type=_parse_positive_int, help="Probe/bench width.")
    qtz.add_argument(
        "--precision",
        default=Precision.FLOAT16.value,
        choices=_PRECISION_CHOICES,
        help="Base compute precision.",
    )
    qtz.add_argument(
        "--exclude-io",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep sensitive input stem, deformable offsets, and final head in float precision.",
    )
    qtz.add_argument(
        "--eval-quality",
        action="store_true",
        help="Evaluate quantized vs full-precision MAE, max diff, and mask IoU on a probe.",
    )
    qtz.add_argument("--benchmark", action="store_true", help="Benchmark baseline vs quantized.")
    qtz.add_argument("--warmup", default=3, type=_parse_positive_int, help="Benchmark warmup runs.")
    qtz.add_argument("--runs", default=10, type=_parse_positive_int, help="Benchmark timed runs.")
    qtz.set_defaults(handler=_cmd_quantize)

    # export
    exp = subparsers.add_parser(
        "export",
        help="Export BiRefNet to StableHLO, VHLO, Orbax, PJRT, LiteRT, or IREE bundles.",
    )
    exp.add_argument(
        "--model",
        default="BiRefNet_lite",
        choices=_MODEL_CHOICES,
        help="Pretrained BiRefNet model preset.",
    )
    exp.add_argument("--weights", default=None, type=str, help="Optional local weights path.")
    exp.add_argument(
        "--format",
        default="stablehlo",
        choices=("stablehlo", "vhlo", "pjrt", "orbax", "litert", "iree"),
        help="Export artifact format.",
    )
    exp.add_argument(
        "-o",
        "--output",
        required=True,
        type=str,
        help="Output file (for stablehlo) or directory (for vhlo, pjrt, orbax, litert, or iree).",
    )
    exp.add_argument(
        "--height", default=1024, type=_parse_positive_int, help="Export input height."
    )
    exp.add_argument("--width", default=1024, type=_parse_positive_int, help="Export input width.")
    exp.add_argument(
        "--precision",
        default=Precision.FLOAT32.value,
        choices=_PRECISION_CHOICES,
        help="Export compute precision.",
    )
    exp.add_argument(
        "--quantize",
        default=None,
        choices=_RECIPE_CHOICES,
        help="Optional data-free analytical quantization scheme applied prior to export.",
    )
    exp.add_argument(
        "--group-size",
        default=None,
        type=_parse_positive_int,
        help="Optional subchannel group size when --quantize is specified.",
    )
    exp.add_argument(
        "--exclude-io",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep sensitive I/O and offset heads in floating point when --quantize is used.",
    )
    exp.add_argument(
        "--platforms",
        default=_DEFAULT_PLATFORMS,
        type=str,
        help="Comma-separated target platforms for StableHLO / Orbax export.",
    )
    exp.add_argument(
        "--iree-backend",
        default="llvm-cpu",
        choices=("llvm-cpu", "vulkan-spirv", "metal-spirv", "cuda"),
        help="IREE HAL target backend when --format iree is selected.",
    )
    exp.add_argument(
        "--iree-cpu",
        default="host",
        type=str,
        help="Target CPU architecture for --iree-backend llvm-cpu (e.g. 'host' or 'generic').",
    )
    exp.set_defaults(handler=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``birefnet-jax`` command-line interface."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    sys.exit(main())
