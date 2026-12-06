# BiRefNet-JAX

High-resolution dichotomous image segmentation (**BiRefNet v1**) implemented natively on the **JAX AI Stack** (`JAX`, `Flax NNX`, `Optax`, `Orbax Checkpoint`, `Grain`, and `Qwix`).

## Architecture & Stack

- **JAX + XLA**: Pure-array NHWC execution (`[B, H, W, C]`), JIT compilation, exact `align_corners=True` bilinear resizing, memory-efficient `jax.lax.scan` + `jax.checkpoint` deformable convolutions, buffer donation, and SPMD `jax.sharding.Mesh` data parallelism.
- **Flax NNX (`flax.nnx`)**: Explicit-state modules for Swin Transformer v1 (`swin_v1_t/s/b/l`), Pyramid Vision Transformer v2 (`pvt_v2_b0/b1/b2/b5`), `ASPP` / `ASPPDeformable`, Bilateral Reference decoder, and Gradient-guided Decoder Training (GDT), with per-stage `nnx.remat` activation checkpointing.
- **Optax**: AdamW with cosine/multistep/constant schedules, global gradient clipping, and declarative `optax.multi_transform` backbone learning-rate scaling or freezing.
- **Orbax Checkpoint**: Atomic, asynchronous OCDBT `Composite` checkpointing saving model parameters, `BatchNorm` statistics, dropout RNG state, optimizer state, EMA shadow state, and Grain iterator position.
- **Grain**: Deterministic, checkpointable `RandomAccessDataSource` -> `MapDataset` -> `IterDataset` pipelines with joint image/mask augmentations.
- **Qwix & Export**: Non-intrusive PTQ/QAT quantization, StableHLO serialization (`flatbuffers`), raw `PJRT_Client_DeserializeAndLoad`-compatible AOT bundles (embedded weights, `const_args == 0`), persistent XLA compilation caching, and XProf tracing.

## Package Layout

| Module | Canonical Scope |
|---|---|
| `birefnet_jax.types` | Domain tensor type aliases (`ImageNHWC`, `MaskNHWC`, `ImageHWC`, `PRNGKey`) and `Precision` enum |
| `birefnet_jax.backbones` | Flax NNX `SwinTransformer` (`swin_v1_t/s/b/l`) and `PVTv2` (`pvt_v2_b0/b1/b2/b5`) backbones |
| `birefnet_jax.models` | `BiRefNet`, `Decoder`, `DeformableConv2d`, `ASPP`, `ASPPDeformable`, decoder/lateral blocks, and `bilinear_resize` |
| `birefnet_jax.weights` | HuggingFace `safetensors` & zero-`torch` restricted `.pth` loaders, NCHW-to-NHWC converters, and atomic Hub downloader |
| `birefnet_jax.losses` | Multi-scale BCE, IoU, SSIM, MAE, structure, Kornia-exact 5x5 Laplacian GDT losses, and DIS/SOD/Matting metrics |
| `birefnet_jax.data` | `SegmentationDirectorySource`, deterministic `JointSegmentationTransform`, and `build_segmentation_dataset` |
| `birefnet_jax.training` | Typed configs & YAML loader, pure EMA, `DataParallelMesh`, Orbax `TrainingCheckpointer`, donated `birefnet_train_step`, and `train_birefnet` |
| `birefnet_jax.inference` | Image preprocessing, two-pass blur-fusion foreground estimation, RGBA cutout, and `BiRefNetPredictor` |
| `birefnet_jax.quantize` | Qwix PTQ/QAT recipes, StableHLO export, raw PJRT bundle export, compilation cache, benchmarking, and XProf tracing |
| `birefnet_jax.cli` | `birefnet-jax` CLI entry point (`segment`, `train`, `quantize`, `export`) |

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

```bash
uv sync --group dev
# Optional: include CPU PyTorch/torchvision/timm for upstream numerical parity tests
uv sync --group dev --group reference
```

When running on GPUs with limited VRAM (e.g. 6–8 GB), disable JAX's upfront memory preallocation:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## CLI Usage

```bash
uv run birefnet-jax --help

# Segment an image or directory into RGBA cutouts (and optional grayscale alpha masks)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax segment \
    photo.jpg -o cutout.png --model BiRefNet_lite --precision float16 --refine-foreground

# Launch training from a YAML configuration
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax train --config train.yaml

# Quantize and benchmark a model with Qwix
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax quantize \
    --model BiRefNet_lite --recipe w8a8_int8 --height 512 --width 512 --benchmark

# Export a static StableHLO artifact or standalone raw PJRT AOT bundle
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run birefnet-jax export \
    --model BiRefNet_lite --format pjrt -o artifacts/birefnet_pjrt --height 512 --width 512
```

## Python Quickstart

### Inference & Foreground Cutout

```python
from PIL import Image

from birefnet_jax.inference import BiRefNetPredictor, PredictorConfig
from birefnet_jax.types import Precision

config = PredictorConfig(
    input_size=(1024, 1024),
    precision=Precision.FLOAT16,
    refine_foreground=True,
)
predictor = BiRefNetPredictor.from_pretrained("BiRefNet_lite", config=config)

rgba = predictor.predict_rgba("photo.jpg")
Image.fromarray(rgba, mode="RGBA").save("cutout.png")
```

### Training with Grain, Remat, Buffer Donation & Orbax Resume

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
    optimizer=OptimizerConfig(learning_rate=1e-4, backbone_lr_scale=0.1),
    ema=EMAConfig(enabled=True, decay=0.999),
    checkpoint=CheckpointConfig(directory="runs/birefnet/checkpoints", resume=True),
    train_data=SegmentationDatasetConfig(
        image_dir="dataset/im",
        mask_dir="dataset/gt",
        batch_size=2,
        augment=AugmentConfig(image_size=(512, 512), enable_augment=True),
    ),
    num_steps=1000,
)
result = train_birefnet(train_cfg)
```

### Standalone PJRT AOT Export

```python
from birefnet_jax.quantize import export_pjrt_bundle
from birefnet_jax.types import Precision
from birefnet_jax.weights import load_pretrained

model = load_pretrained("BiRefNet_lite", precision=Precision.FLOAT16)
meta = export_pjrt_bundle(
    model,
    "artifacts/birefnet_lite_pjrt",
    height=1024,
    width=1024,
    model_name="BiRefNet_lite",
)
# Writes executable.pjrt (const_args == 0, raw PJRT bytes) and metadata.json
```

## Runnable Examples

- `examples/infer_cutout.py` — High-resolution mask prediction and blur-fusion RGBA foreground cutout.
- `examples/train_birefnet.py` — End-to-end Grain + Orbax + `remat` training script.
- `examples/quantize_and_export.py` — Qwix quantization, latency benchmarking, StableHLO export, and PJRT AOT bundle generation.

## Verification & Parity Testing

```bash
# Formatting, linting, and static type checking
uv run ruff format --check src tests examples
uv run ruff check src tests examples
uv run pyrefly check
uv run pyright src examples

# Core unit and integration test suite
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest -m "not parity" -v

# Upstream PyTorch numerical parity suite (requires `--group reference`)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests/parity/ -v
```
