# BiRefNet-JAX

High-resolution dichotomous image segmentation (BiRefNet) implemented natively on the JAX AI Stack.

## Architecture & Stack

- **JAX + XLA**: Pure-array computations, JIT compilation, `vmap`, buffer donation, and NHWC tensor layout.
- **Flax NNX (`flax.nnx`)**: Object-oriented backbone and bilateral reference decoder modules (`SwinTransformer`, `PVTv2`, `BiRefNet`).
- **Optax**: Multi-scale segmentation optimization, learning-rate schedules, and gradient transformations.
- **Orbax Checkpoint**: Asynchronous OCDBT checkpointing for model parameters, optimizer states, and Grain data iterators.
- **Grain**: Deterministic, checkpointable segmentation input pipelines.
- **Qwix**: Non-intrusive PTQ/QAT quantization, StableHLO/PJRT AOT export, and XProf profiling.

## Package Layout

| Package | Canonical Scope |
|---|---|
| `birefnet_jax.types` | Domain tensor type aliases, precision enums, and PRNG key types |
| `birefnet_jax.backbones` | Flax NNX Swin Transformer v1 and Pyramid Vision Transformer v2 backbones |
| `birefnet_jax.models` | BiRefNet architecture, deformable convolutions, ASPP, lateral, and decoder blocks |
| `birefnet_jax.weights` | HuggingFace safetensors and PyTorch `.pth` loaders and NCHW-to-NHWC converters |
| `birefnet_jax.losses` | BCE, IoU, SSIM, MAE, Laplacian GDT losses, and segmentation metrics |
| `birefnet_jax.data` | Deterministic Grain `MapDataset` and `IterDataset` segmentation pipelines |
| `birefnet_jax.training` | Optax training loops, `remat`, buffer donation, SPMD sharding, and Orbax checkpointing |
| `birefnet_jax.inference` | High-resolution segmentation inference, XLA compilation cache, and foreground cutout |
| `birefnet_jax.quantize` | Non-intrusive Qwix quantization, StableHLO/PJRT export, and benchmarking |

## Installation & Verification

```bash
uv sync --group dev
uv run ruff format --check src tests
uv run ruff check src tests
uv run pyrefly check
uv run pyright src
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest -v
```
