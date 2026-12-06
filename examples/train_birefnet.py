"""Example: Train BiRefNet-JAX with Grain data loading and Orbax composite checkpointing.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python examples/train_birefnet.py \
        --image-dir /path/to/im --mask-dir /path/to/gt --work-dir runs/birefnet
"""

import argparse
from pathlib import Path

from birefnet_jax.data import AugmentConfig, SegmentationDatasetConfig
from birefnet_jax.losses import PixLossConfig
from birefnet_jax.models import birefnet_swin_t_config
from birefnet_jax.types import Precision


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiRefNet-JAX on an image/mask directory.")
    parser.add_argument("--image-dir", required=True, type=Path, help="Training RGB images dir.")
    parser.add_argument("--mask-dir", required=True, type=Path, help="Training GT masks dir.")
    parser.add_argument("--work-dir", default=Path("runs/birefnet"), type=Path, help="Output dir.")
    parser.add_argument("--size", default=512, type=int, help="Square training resolution.")
    parser.add_argument("--batch-size", default=2, type=int, help="Global batch size.")
    parser.add_argument("--steps", default=200, type=int, help="Total training steps.")
    parser.add_argument(
        "--precision",
        default="bfloat16",
        choices=("float32", "float16", "bfloat16"),
        help="Training compute precision.",
    )
    args = parser.parse_args()

    from birefnet_jax.training import (
        BiRefNetTrainConfig,
        CheckpointConfig,
        OptimizerConfig,
        train_birefnet,
    )

    model_cfg = birefnet_swin_t_config(precision=Precision(args.precision), remat=True)
    data_cfg = SegmentationDatasetConfig(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        batch_size=args.batch_size,
        seed=42,
        shuffle=True,
        num_epochs=None,
        drop_remainder=True,
        augment=AugmentConfig(image_size=(args.size, args.size), enable_augment=True),
    )
    train_cfg = BiRefNetTrainConfig(
        model=model_cfg,
        train_data=data_cfg,
        loss=PixLossConfig.dis5k(),
        optimizer=OptimizerConfig(learning_rate=1e-4),
        checkpoint=CheckpointConfig(directory=args.work_dir / "checkpoints"),
        num_steps=args.steps,
    )
    result = train_birefnet(train_cfg)
    print(f"Finished training: {result}")


if __name__ == "__main__":
    main()
