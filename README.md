# BiRefNet-JAX

High-resolution dichotomous image segmentation (**BiRefNet v1**) implemented natively on the **JAX AI Stack** (`JAX`, `Flax NNX`, `Optax`, `Orbax Checkpoint`, `Grain`, and `Qwix`).

## Architecture & Stack

- **JAX + XLA**: Pure-array NHWC execution (`[B, H, W, C]`), JIT compilation, exact `align_corners=True` bilinear resizing, bounded-memory `jax.lax.map` chunked Swin/PVTv2 attention, MLP, deformable convolutions, and full-resolution patch strips, buffer donation, multi-host SPMD `AxisType.Explicit` data parallelism (`jax.make_mesh`), and XProf `StepTraceAnnotation` profiling.
- **Flax NNX (`flax.nnx`)**: Explicit-state modules for Swin Transformer v1 (`swin_v1_t/s/b/l`), Pyramid Vision Transformer v2 (`pvt_v2_b0/b1/b2/b5`), `ASPP` / `ASPPDeformable`, Bilateral Reference decoder, Gradient-guided Decoder Training (GDT), exact eval `BatchNorm` folding (`fold_eval_batch_norms`), CPU-staged zero-duplication checkpoint loading, and per-stage `nnx.remat` activation checkpointing.
- **Optax**: AdamW with cosine/multistep/constant schedules, global gradient clipping, gradient accumulation via `optax.MultiSteps`, and declarative `optax.multi_transform` backbone learning-rate scaling or freezing.
- **Orbax Checkpoint (`v1`)**: Atomic, asynchronous checkpointing with configurable OCDBT (`use_ocdbt`) saving model parameters, `BatchNorm` statistics, dropout RNG state, optimizer state, EMA shadow state, and Grain iterator state (`GrainIteratorCheckpointable`).
- **Grain**: Deterministic, checkpointable `RandomAccessDataSource` -> `MapDataset` -> `IterDataset` pipelines with `etils.epath` local/`gs://` storage support, multi-host process sharding, multiprocessing prefetch (`mp_prefetch`), and joint image/mask augmentations.
- **Qwix & Export**: Data-free analytical weight and dynamic activation quantization (`W8_INT8`, `W4_NF4`, `W4_INT4`, `W8A8_INT8`, `W8A8_FP8`) requiring zero training or calibration data, sensitive-layer exclusions (`QuantRecipe.birefnet_safe`), packed 4-bit/8-bit `QArray` HBM compression (`estimate_model_bytes`), MAE/IoU quality evaluation, multi-platform StableHLO serialization (`cpu`, `cuda`, `tpu`), stateless StableHLO + Orbax TensorStore serving bundles (`--format orbax`), raw `PJRT_Client_DeserializeAndLoad`-compatible AOT bundles (`const_args == 0`), and persistent XLA compilation caching.

## Package Layout

| Module | Canonical Scope |
|---|---|
| `birefnet_jax.types` | Domain tensor type aliases (`ImageNHWC`, `MaskNHWC`, `ImageHWC`, `PRNGKey`) and `Precision` enum |
| `birefnet_jax.backbones` | Flax NNX `SwinTransformer` (`swin_v1_t/s/b/l`) and `PVTv2` (`pvt_v2_b0/b1/b2/b5`) backbones |
| `birefnet_jax.models` | `BiRefNet`, `Decoder`, `DeformableConv2d`, `ASPP`, `ASPPDeformable`, decoder/lateral blocks, and `bilinear_resize` |
| `birefnet_jax.weights` | HuggingFace `safetensors` & zero-`torch` restricted `.pth` loaders, NCHW-to-NHWC converters, and atomic Hub downloader |
| `birefnet_jax.losses` | Multi-scale BCE, IoU, SSIM, MAE, structure, Kornia-exact 5x5 Laplacian GDT losses, and DIS/SOD/Matting metrics |
| `birefnet_jax.data` | `SegmentationDirectorySource` (`epath`), deterministic `JointSegmentationTransform`, and `build_segmentation_dataset` |
| `birefnet_jax.training` | Typed configs & YAML loader, pure EMA, `DataParallelMesh`, Orbax v1 `TrainingCheckpointer`, donated `birefnet_train_step`, and `train_birefnet` |
| `birefnet_jax.inference` | Image preprocessing, two-pass blur-fusion foreground estimation, RGBA cutout, and `BiRefNetPredictor` |
| `birefnet_jax.quantize` | Data-free Qwix recipes (`W8_INT8`, `W4_NF4`, `W4_INT4`, `W8A8_INT8`, `W8A8_FP8`), memory auditing, StableHLO/Orbax/PJRT export, compilation cache, benchmarking, and XProf tracing |
| `birefnet_jax.cli` | `birefnet-jax` CLI entry point (`segment`, `train`, `quantize`, `export`) |
| `crates/birefnet-core` | Pure-Rust NHWC preprocessing, `align_corners=True` mask postprocessing, blur-fusion cutouts, and bundle metadata |
| `crates/birefnet-server` | Python-free server runtime (`ryft-pjrt` OpenXLA PJRT C API + `axum` HTTP API) |
| `crates/birefnet-client` | Python-free on-device client CLI (`litert` Google LiteRT 2.x XNNPACK CPU / ML Drift GPU) |
| `crates/birefnet-iree` | Python-free cross-platform client CLI (`eerie` IREE `.vmfb` HAL/VM runtime for CPU, Vulkan, Metal) |

## Supported Pretrained Models

All official HuggingFace `ZhengPeng7/BiRefNet*` v1 checkpoints are registered in `birefnet_jax.weights.PRETRAINED_MODELS` and load directly into Flax NNX without PyTorch:

| Preset Name | HuggingFace Repo | Backbone | Default Resolution |
|---|---|---|---|
| `BiRefNet` | `ZhengPeng7/BiRefNet` | `swin_v1_l` | `1024x1024` |
| `BiRefNet_lite` | `ZhengPeng7/BiRefNet_lite` | `swin_v1_t` | `1024x1024` |
| `BiRefNet_lite-2K` | `ZhengPeng7/BiRefNet_lite-2K` | `swin_v1_t` | `1440x2560` |
| `BiRefNet-matting` | `ZhengPeng7/BiRefNet-matting` | `swin_v1_l` | `1024x1024` |
| `BiRefNet-portrait` | `ZhengPeng7/BiRefNet-portrait` | `swin_v1_l` | `1024x1024` |
| `BiRefNet_HR` | `ZhengPeng7/BiRefNet_HR` | `swin_v1_l` | `2048x2048` |
| `BiRefNet-DIS5K` | `ZhengPeng7/BiRefNet-DIS5K` | `swin_v1_l` | `1024x1024` |

## Installation

Select the JAX hardware backend extra matching your accelerator (`cuda13`, `cuda12`, `tpu`, or `cpu`):

```bash
# NVIDIA GPU (CUDA 13)
uv sync --extra cuda13 --group dev

# NVIDIA GPU (CUDA 12)
uv sync --extra cuda12 --group dev

# Google Cloud TPU
uv sync --extra tpu --group dev

# CPU-only (CI, macOS, or non-GPU hosts)
uv sync --extra cpu --group dev

# Optional: include CPU PyTorch/torchvision/timm for upstream numerical parity tests
uv sync --extra cuda13 --group dev --group reference
```

When running on GPUs with limited VRAM (e.g. 6–8 GB), disable JAX's upfront memory preallocation:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## CLI Usage

```bash
uv run birefnet-jax --help

# Segment an image with high-resolution BiRefNet_HR (Swin-Large, 2048x2048) using data-free 4-bit NF4 weights on 6 GB VRAM
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax segment \
    photo.jpg -o cutout.png --model BiRefNet_HR --precision float16 --quantize w4_nf4 --refine-foreground

# Launch training from a YAML configuration with CLI overrides and XProf tracing
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax train \
    --config train.yaml --pretrained weights/birefnet_lite.safetensors --steps 1000 \
    --grad-accum-steps 4 --trace-dir runs/birefnet/trace

# Apply data-free analytical quantization with sensitive-layer protection, memory report, and benchmarking
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax quantize \
    --model BiRefNet --recipe w8_int8 --precision float16 --height 1024 --width 1024 \
    --exclude-io --eval-quality --benchmark

# Export a quantized stateless StableHLO + Orbax TensorStore serving bundle
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax export \
    --model BiRefNet_lite --format orbax -o artifacts/birefnet_serving \
    --precision float16 --quantize w4_nf4 --height 1024 --width 1024 --platforms cpu,cuda,tpu

# Export a standalone raw PJRT AOT bundle (embedded weights, const_args == 0)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax export \
    --model BiRefNet_lite --format pjrt -o artifacts/birefnet_pjrt --height 512 --width 512

# Export portable StableHLO VHLO bytecode for hardware-independent PJRT compilation
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax export \
    --model BiRefNet_lite --format vhlo -o artifacts/birefnet_vhlo --height 512 --width 512 --platforms cpu,cuda,tpu

# Export a Google LiteRT (.tflite) on-device bundle directly from StableHLO (no TensorFlow)
JAX_PLATFORMS=cpu uv run --with litert-converter birefnet-jax export \
    --model BiRefNet_lite --format litert -o artifacts/birefnet_litert --height 512 --width 512

# Export an AOT-compiled IREE (.vmfb) bundle directly from StableHLO (llvm-cpu, vulkan-spirv, metal-spirv)
JAX_PLATFORMS=cpu uv run --with iree-base-compiler==3.13.0 birefnet-jax export \
    --model BiRefNet_lite --format iree --iree-backend llvm-cpu -o artifacts/birefnet_iree --height 512 --width 512
```

## Python-Free Rust Inference (Server & Client)

The Rust workspace (`Cargo.toml`, Edition 2024, `#![forbid(unsafe_code)]`) provides three separate Python-free inference runtimes sharing `crates/birefnet-core`:

- **Server (`birefnet-server`)** — Drives the OpenXLA **PJRT C API** (`ryft-pjrt`) over either an AOT-compiled `executable.pjrt` bundle (`--format pjrt`, zero-compile load) or portable StableHLO VHLO bytecode (`--format vhlo`, compiled on startup via `PJRT_Client_Compile`), exposed via an `axum` HTTP API (`GET /health`, `POST /segment`) and a single-shot `infer` subcommand.
- **Client — LiteRT (`birefnet-client`)** — Drives **Google LiteRT 2.x** (`litert`, XNNPACK CPU / ML Drift GPU) directly on `.tflite` models exported from `jax.export` StableHLO via `litert-converter` (`--format litert`), packaged as a standalone on-device CLI.
- **Client — IREE (`birefnet-iree`)** — Drives the **IREE HAL/VM runtime** (`eerie`) directly on AOT-compiled `.vmfb` modules (`--format iree`), targeting multi-threaded CPU (`local-task`), Vulkan (`vulkan`), or Apple Metal (`metal`).

```bash
# Build both Python-free binaries
cargo build --release --workspace

# --- Server (OpenXLA PJRT + Axum HTTP) ---
# Start HTTP server using built-in CPU PJRT plugin (portable VHLO bundle)
./target/release/birefnet-server serve --bundle artifacts/birefnet_vhlo --plugin cpu --bind 127.0.0.1:8080

# Or load a CUDA PJRT plugin (e.g. from jax-cuda13-pjrt) with an AOT executable.pjrt bundle
./target/release/birefnet-server serve \
    --bundle artifacts/birefnet_pjrt \
    --plugin .venv/lib/python3.13/site-packages/jax_plugins/xla_cuda13/xla_cuda_plugin.so \
    --bind 127.0.0.1:8080

# Call the HTTP server
curl -s http://127.0.0.1:8080/health
curl -s -X POST "http://127.0.0.1:8080/segment?format=rgba&refine=true" \
    --data-binary @photo.jpg -o cutout_server.png

# --- Client (Google LiteRT on-device CLI) ---
# Run standalone client inference (auto prefers ML Drift GPU with XNNPACK CPU fallback)
./target/release/birefnet-client \
    --model artifacts/birefnet_litert \
    photo.jpg -o cutout_client.png --accelerator auto

# --- Client (IREE .vmfb HAL/VM CLI) ---
# Run standalone IREE inference (auto matches target_backend: local-task, vulkan, metal)
./target/release/birefnet-iree \
    --bundle artifacts/birefnet_iree \
    photo.jpg -o cutout_iree.png --driver auto
```

## Python Quickstart

### Inference & Foreground Cutout

```python
from PIL import Image

from birefnet_jax.inference import BiRefNetPredictor, PredictorConfig
from birefnet_jax.quantize import QuantScheme
from birefnet_jax.types import Precision

config = PredictorConfig(
    input_size=(2048, 2048),
    precision=Precision.FLOAT16,
    quantize=QuantScheme.W4_NF4,
    refine_foreground=True,
)
predictor = BiRefNetPredictor.from_pretrained("BiRefNet_HR", config=config)

rgba = predictor.predict_rgba("photo.jpg")
Image.fromarray(rgba, mode="RGBA").save("cutout.png")
```

### Training with Explicit Sharding, Grain, Remat, Gradient Accumulation & Orbax v1 Resume

```python
from birefnet_jax.data import AugmentConfig, SegmentationDatasetConfig
from birefnet_jax.losses import PixLossConfig
from birefnet_jax.models import birefnet_swin_t_config
from birefnet_jax.training import (
    BiRefNetTrainConfig,
    CheckpointConfig,
    EMAConfig,
    OptimizerConfig,
    train_birefnet,
)
from birefnet_jax.types import Precision

train_cfg = BiRefNetTrainConfig(
    model=birefnet_swin_t_config(precision=Precision.BFLOAT16, remat=True),
    loss=PixLossConfig.dis5k(),
    optimizer=OptimizerConfig(
        learning_rate=1e-4,
        backbone_lr_scale=0.1,
        grad_accum_steps=4,
    ),
    ema=EMAConfig(enabled=True, decay=0.999),
    checkpoint=CheckpointConfig(
        directory="runs/birefnet/checkpoints",
        resume=True,
        use_ocdbt=True,
    ),
    train_data=SegmentationDatasetConfig(
        image_dir="dataset/im",
        mask_dir="dataset/gt",
        batch_size=2,
        shard_by_process=True,
        worker_count=2,
        augment=AugmentConfig(image_size=(512, 512), enable_augment=True),
    ),
    num_steps=1000,
)
result = train_birefnet(train_cfg, trace_dir="runs/birefnet/trace")
```

### Data-Free Analytical Quantization & Orbax Serving Export

```python
import jax

from birefnet_jax.quantize import (
    QuantRecipe,
    QuantScheme,
    estimate_model_bytes,
    evaluate_quantization_quality,
    export_orbax_serving_bundle,
    load_orbax_serving_bundle,
    quantize_model,
)
from birefnet_jax.types import Precision
from birefnet_jax.weights import load_pretrained

model = load_pretrained("BiRefNet_lite", precision=Precision.FLOAT16)
recipe = QuantRecipe.birefnet_safe(scheme=QuantScheme.W8_INT8)
q_model = quantize_model(model, recipe)

base_mem = estimate_model_bytes(model)
q_mem = estimate_model_bytes(q_model)
print(f"Weights: {base_mem.packed_mib:.1f} MiB -> {q_mem.packed_mib:.1f} MiB")

probe = jax.random.normal(
    jax.random.key(0), (1, 1024, 1024, 3), dtype=Precision.FLOAT16.to_dtype()
)
report = evaluate_quantization_quality(model, q_model, [probe])
print(f"MAE={report.mae:.5f}, IoU={report.mask_iou:.4f}")

# Export stateless StableHLO graph + quantized Orbax TensorStore weights
meta = export_orbax_serving_bundle(
    q_model,
    "artifacts/birefnet_lite_serving",
    height=1024,
    width=1024,
    platforms=("cpu", "cuda", "tpu"),
    model_name="BiRefNet_lite",
)
exported, weights, loaded_meta = load_orbax_serving_bundle("artifacts/birefnet_lite_serving")
```

## Runnable Examples

- `examples/infer_cutout.py` — High-resolution mask prediction and blur-fusion RGBA foreground cutout.
- `examples/train_birefnet.py` — End-to-end Grain + Orbax v1 + `remat` training script.
- `examples/quantize_and_export.py` — Qwix quantization, latency benchmarking, StableHLO export, and PJRT AOT bundle generation.

## Verification & Parity Testing

```bash
# Formatting, linting, and static type checking
uv run ruff format --check src tests examples
uv run ruff check src tests examples
uv run pyrefly check

# CPU-only portable test suite (matches GitHub Actions CI)
JAX_PLATFORMS=cpu uv run pytest -m "not parity and not gpu" -v

# Full GPU unit and integration test suite
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest -m "not parity" -v

# Upstream PyTorch numerical parity suite (requires `--group reference`)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests/parity/ -v

# Rust formatting, linting, tests, and docs
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps
```
