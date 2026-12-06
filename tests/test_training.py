"""End-to-end tests for BiRefNet-JAX training pipeline, EMA, sharding, and Orbax resume."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

import grain
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from flax import nnx

from birefnet_jax.backbones import SwinConfig
from birefnet_jax.data import AugmentConfig, SegmentationDatasetConfig, build_segmentation_dataset
from birefnet_jax.losses import PixLossConfig
from birefnet_jax.models import BackboneName, BiRefNetConfig, DecoderAttentionType
from birefnet_jax.training import (
    BiRefNetTrainConfig,
    CheckpointConfig,
    EMAConfig,
    LRScheduleType,
    OptimizerConfig,
    TrainingCheckpointer,
    birefnet_train_step,
    create_data_parallel_sharding,
    create_train_state,
    effective_ema_decay,
    ema_model,
    evaluate_birefnet,
    load_train_config,
    resolve_finetune_loss_config,
    train_birefnet,
)
from birefnet_jax.types import Precision

if TYPE_CHECKING:
    from pathlib import Path


class _SyntheticSegSource(grain.sources.RandomAccessDataSource[dict[str, np.ndarray]]):
    """Deterministic in-memory RGB + circle-mask dataset for fast training tests."""

    def __init__(self, count: int = 16, size: int = 64) -> None:
        self._count = count
        self._size = size
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        self._samples: list[dict[str, np.ndarray]] = []
        for idx in range(count):
            cy = size * (0.35 + 0.02 * (idx % 5))
            cx = size * (0.35 + 0.02 * ((idx // 5) % 5))
            radius = size * 0.25
            inside = ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius**2
            mask = (inside.astype(np.uint8) * 255)[:, :, None]
            img = np.full((size, size, 3), 30, dtype=np.uint8)
            img[inside] = np.array([220, 180, 60], dtype=np.uint8)
            self._samples.append({"image": img, "mask": mask[:, :, 0]})

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        sample = self._samples[index]
        return {"image": sample["image"].copy(), "mask": sample["mask"].copy()}


def _tiny_model_config(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> BiRefNetConfig:
    return BiRefNetConfig(
        backbone=BackboneName.SWIN_V1_T,
        backbone_config=SwinConfig(
            embed_dim=16,
            depths=(2, 2, 2, 2),
            num_heads=(2, 2, 4, 8),
            window_size=4,
            mlp_ratio=2.0,
            drop_path_rate=0.0,
        ),
        dec_att=DecoderAttentionType.NONE,
        precision=precision,
        remat=remat,
    )


def _synthetic_batch(batch_size: int = 2, size: int = 64) -> tuple[jax.Array, jax.Array]:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    mask_2d = (((yy - size / 2.0) ** 2 + (xx - size / 2.0) ** 2) <= (size * 0.28) ** 2).astype(
        np.float32
    )
    img = np.where(mask_2d[:, :, None] > 0.5, 1.5, -1.5).astype(np.float32)
    img = np.repeat(img, 3, axis=-1)
    images = jnp.asarray(np.stack([img] * batch_size, axis=0))
    masks = jnp.asarray(np.stack([mask_2d[:, :, None]] * batch_size, axis=0))
    return images, masks


def test_training_reduces_loss_updates_batchnorm_and_ema() -> None:
    cfg = BiRefNetTrainConfig(
        model=_tiny_model_config(),
        loss=PixLossConfig(bce=10.0, iou=0.5, ssim=2.0, gdt_weight=0.5),
        optimizer=OptimizerConfig(
            learning_rate=3e-3,
            weight_decay=1e-4,
            schedule=LRScheduleType.CONSTANT,
            grad_clip_norm=5.0,
        ),
        ema=EMAConfig(enabled=True, decay=0.9),
        num_steps=15,
        seed=42,
    )
    state = create_train_state(cfg)
    assert state.ema_state is not None

    images, masks = _synthetic_batch(batch_size=2, size=64)
    init_bn_means = [
        np.asarray(leaf).copy() for leaf in jax.tree.leaves(nnx.state(state.model, nnx.BatchStat))
    ]
    init_ema = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(state.ema_state)]

    losses: list[float] = []
    for step in range(1, 16):
        metrics, next_ema = birefnet_train_step(
            state.model,
            state.optimizer,
            state.ema_state,
            images,
            masks,
            loss_config=cfg.loss,
            ema_decay=effective_ema_decay(cfg.ema, step),
        )
        state.ema_state = next_ema
        losses.append(float(metrics.total_loss))
        assert bool(jnp.isfinite(metrics.total_loss))
        assert bool(jnp.isfinite(metrics.grad_norm))

    assert losses[-1] < losses[0] * 0.6

    # Verify BatchNorm running statistics updated and remain finite.
    final_bn = [np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(state.model, nnx.BatchStat))]
    assert any(not np.allclose(a, b) for a, b in zip(init_bn_means, final_bn, strict=True))
    assert all(np.all(np.isfinite(a)) for a in final_bn)

    # Verify EMA shadow weights updated and differ from live weights without NaN/Inf.
    assert state.ema_state is not None
    final_ema = [np.asarray(leaf) for leaf in jax.tree.leaves(state.ema_state)]
    final_live = [
        np.asarray(leaf)
        for leaf in jax.tree.leaves(nnx.state(state.model, (nnx.Param, nnx.BatchStat)))
    ]
    assert any(not np.allclose(a, b) for a, b in zip(init_ema, final_ema, strict=True))
    assert any(not np.allclose(a, b) for a, b in zip(final_ema, final_live, strict=True))
    assert all(np.all(np.isfinite(a)) for a in final_ema)

    # Non-destructive EMA model clone runs evaluation cleanly.
    cloned = ema_model(state.model, state.ema_state)
    eval_metrics = evaluate_birefnet(
        cloned,
        [{"image": np.asarray(images), "mask": np.asarray(masks)}],
    )
    assert 0.0 <= eval_metrics.mae <= 1.0
    assert 0.0 <= eval_metrics.iou <= 1.0


def test_donate_argnames_hlo_aliasing_remat_and_float16() -> None:
    cfg = BiRefNetTrainConfig(
        model=_tiny_model_config(precision=Precision.FLOAT16, remat=True),
        loss=PixLossConfig(bce=10.0, iou=0.5, ssim=0.0, gdt_weight=0.5),
        optimizer=OptimizerConfig(learning_rate=1e-3, grad_clip_norm=1.0),
        ema=EMAConfig(enabled=True, decay=0.95),
        num_steps=5,
        seed=3,
    )
    state = create_train_state(cfg)
    images, masks = _synthetic_batch(batch_size=2, size=64)

    lowered = birefnet_train_step.lower(
        state.model,
        state.optimizer,
        state.ema_state,
        images,
        masks,
        loss_config=cfg.loss,
        ema_decay=jnp.asarray(0.95, dtype=jnp.float32),
    )
    compiled = lowered.compile()
    hlo_text = compiled.as_text()
    assert hlo_text is not None
    assert "input_output_alias" in hlo_text
    mem = compiled.memory_analysis()
    assert mem is not None
    assert mem.alias_size_in_bytes > 0

    for _ in range(3):
        metrics, next_ema = birefnet_train_step(
            state.model,
            state.optimizer,
            state.ema_state,
            images,
            masks,
            loss_config=cfg.loss,
            ema_decay=jnp.asarray(0.95, dtype=jnp.float32),
        )
        state.ema_state = next_ema
        assert bool(jnp.isfinite(metrics.total_loss))
        assert bool(jnp.isfinite(metrics.grad_norm))

    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree.leaves(nnx.state(state.model, nnx.Param))
    )


def test_freeze_backbone_keeps_bb_bit_identical_while_decoder_updates() -> None:
    cfg = BiRefNetTrainConfig(
        model=_tiny_model_config(),
        loss=PixLossConfig(bce=5.0, iou=0.5, ssim=0.0, gdt_weight=0.5),
        optimizer=OptimizerConfig(
            learning_rate=2e-3,
            weight_decay=1e-2,
            freeze_backbone=True,
            schedule=LRScheduleType.CONSTANT,
        ),
        ema=EMAConfig(enabled=False),
        num_steps=5,
        seed=11,
    )
    state = create_train_state(cfg)
    images, masks = _synthetic_batch(batch_size=2, size=64)

    bb_before = [
        np.asarray(x).copy() for x in jax.tree.leaves(nnx.state(state.model.bb, nnx.Param))
    ]
    dec_before = [
        np.asarray(x).copy() for x in jax.tree.leaves(nnx.state(state.model.decoder, nnx.Param))
    ]

    for _ in range(3):
        metrics, state.ema_state = birefnet_train_step(
            state.model,
            state.optimizer,
            state.ema_state,
            images,
            masks,
            loss_config=cfg.loss,
            ema_decay=0.0,
        )
        assert bool(jnp.isfinite(metrics.total_loss))

    bb_after = [np.asarray(x) for x in jax.tree.leaves(nnx.state(state.model.bb, nnx.Param))]
    dec_after = [np.asarray(x) for x in jax.tree.leaves(nnx.state(state.model.decoder, nnx.Param))]

    for before, after in zip(bb_before, bb_after, strict=True):
        np.testing.assert_array_equal(after, before)
    assert any(not np.allclose(b, a) for b, a in zip(dec_before, dec_after, strict=True))


def test_orbax_composite_checkpoint_save_and_deterministic_resume(tmp_path: Path) -> None:
    source = _SyntheticSegSource(count=12, size=64)
    aug = AugmentConfig(image_size=(64, 64), enable_augment=False)
    data_cfg = SegmentationDatasetConfig(
        image_dir=tmp_path,
        mask_dir=tmp_path,
        batch_size=2,
        seed=5,
        shuffle=True,
        num_epochs=None,
        augment=aug,
        num_threads=0,
        prefetch_buffer_size=0,
    )
    ckpt_dir = tmp_path / "orbax_ckpts"
    train_cfg = BiRefNetTrainConfig(
        model=_tiny_model_config(),
        loss=PixLossConfig(bce=5.0, iou=0.5, ssim=0.0, gdt_weight=0.5),
        optimizer=OptimizerConfig(learning_rate=1e-3, schedule=LRScheduleType.COSINE),
        ema=EMAConfig(enabled=True, decay=0.95),
        checkpoint=CheckpointConfig(
            directory=ckpt_dir,
            save_interval_steps=2,
            max_to_keep=2,
            enable_async=False,
            resume=True,
        ),
        train_data=data_cfg,
        val_data=SegmentationDatasetConfig(
            image_dir=tmp_path,
            mask_dir=tmp_path,
            batch_size=2,
            seed=5,
            shuffle=False,
            num_epochs=1,
            augment=aug,
            num_threads=0,
            prefetch_buffer_size=0,
        ),
        num_steps=2,
        eval_interval_steps=2,
        eval_max_batches=2,
        seed=19,
    )

    result = train_birefnet(train_cfg, train_source=source, val_source=source)
    assert result.final_step == 2
    assert result.last_checkpoint_step == 2
    assert len(result.loss_history) == 2
    assert len(result.eval_history) == 1

    # Restore into a completely fresh state + iterator and verify bit-exact match.
    fresh_state = create_train_state(
        BiRefNetTrainConfig(
            model=train_cfg.model,
            optimizer=train_cfg.optimizer,
            ema=train_cfg.ema,
            num_steps=train_cfg.num_steps,
            seed=999,
        )
    )
    fresh_iter = iter(build_segmentation_dataset(data_cfg, source=source))
    ref_iter = iter(build_segmentation_dataset(data_cfg, source=source))
    for _ in range(2):
        next(ref_iter)

    with TrainingCheckpointer(train_cfg.checkpoint) as ckpt:
        restored_step = ckpt.restore(fresh_state, data_iter=fresh_iter)

    assert restored_step == 2
    assert fresh_state.step == 2

    def _to_np(leaf: jax.Array) -> np.ndarray:
        if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            return np.asarray(jax.random.key_data(leaf))
        return np.asarray(leaf)

    # Params, BatchStats, RngState, optimizer state, and EMA state match bit-for-bit.
    for expected, actual in zip(
        jax.tree.leaves(nnx.state(result.train_state.model)),
        jax.tree.leaves(nnx.state(fresh_state.model)),
        strict=True,
    ):
        np.testing.assert_array_equal(_to_np(actual), _to_np(expected))
    for expected, actual in zip(
        jax.tree.leaves(nnx.state(result.train_state.optimizer)),
        jax.tree.leaves(nnx.state(fresh_state.optimizer)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert result.train_state.ema_state is not None
    assert fresh_state.ema_state is not None
    for expected, actual in zip(
        jax.tree.leaves(result.train_state.ema_state),
        jax.tree.leaves(fresh_state.ema_state),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    # Next Grain batch matches reference iterator exactly.
    expected_batch = next(ref_iter)
    actual_batch = next(fresh_iter)
    np.testing.assert_array_equal(actual_batch["image"], expected_batch["image"])
    np.testing.assert_array_equal(actual_batch["mask"], expected_batch["mask"])

    # Resuming train_birefnet with num_steps=4 continues cleanly from step 2 -> 4.
    resume_cfg = BiRefNetTrainConfig(
        model=train_cfg.model,
        loss=train_cfg.loss,
        optimizer=train_cfg.optimizer,
        ema=train_cfg.ema,
        checkpoint=train_cfg.checkpoint,
        train_data=data_cfg,
        num_steps=4,
        eval_interval_steps=0,
        seed=19,
    )
    resumed = train_birefnet(resume_cfg, train_source=source)
    assert resumed.final_step == 4
    assert [s for s, _ in resumed.loss_history] == [3, 4]


def test_data_parallel_mesh_single_gpu_and_two_device_cpu_spmd() -> None:
    mesh = create_data_parallel_sharding()
    assert mesh.num_devices >= 1

    batch = {
        "image": np.zeros((mesh.num_devices * 2, 16, 16, 3), dtype=np.float32),
        "mask": np.zeros((mesh.num_devices * 2, 16, 16, 1), dtype=np.float32),
    }
    sharded = mesh.shard_batch(batch)
    assert sharded["image"].shape == (mesh.num_devices * 2, 16, 16, 3)

    # Verify multi-device SPMD batch sharding on 2 simulated CPU devices.
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    code = (
        "import numpy as np; "
        "from birefnet_jax.training import create_data_parallel_sharding; "
        "m = create_data_parallel_sharding(); "
        "assert m.num_devices == 2; "
        "b = m.shard_batch({'image': np.ones((4, 8, 8, 3), dtype=np.float32)}); "
        "shards = b['image'].addressable_shards; "
        "assert len(shards) == 2; "
        "assert all(s.data.shape == (2, 8, 8, 3) for s in shards)"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, check=False, capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode()


def test_yaml_train_config_and_finetune_loss_schedule(tmp_path: Path) -> None:
    yaml_file = tmp_path / "train.yaml"
    yaml_data = {
        "model": {
            "backbone": "swin_v1_t",
            "precision": "bfloat16",
            "remat": True,
        },
        "loss": {"bce": 30.0, "iou": 0.5, "ssim": 10.0, "mae": 100.0},
        "optimizer": {
            "learning_rate": 5e-5,
            "schedule": "multistep",
            "decay_milestones": [50, 80],
            "backbone_lr_scale": 0.1,
            "freeze_backbone": False,
        },
        "ema": {"enabled": True, "decay": 0.995, "warmup_steps": 10},
        "checkpoint": {"directory": str(tmp_path / "ckpts"), "save_interval_steps": 25},
        "num_steps": 100,
        "finetune_last_epochs": -2,
        "steps_per_epoch": 10,
    }
    yaml_file.write_text(yaml.safe_dump(yaml_data), encoding="utf-8")

    loaded = load_train_config(yaml_file)
    assert loaded.model.backbone is BackboneName.SWIN_V1_T
    assert loaded.model.precision is Precision.BFLOAT16
    assert loaded.model.remat is True
    assert loaded.optimizer.schedule is LRScheduleType.MULTISTEP
    assert loaded.optimizer.decay_milestones == (50, 80)
    assert loaded.optimizer.backbone_lr_scale == pytest.approx(0.1)

    # Fine-tuning schedule: 100 steps / 10 steps_per_epoch = 10 epochs; last 2 are epochs 9 & 10.
    base = PixLossConfig.general()
    early = resolve_finetune_loss_config(
        base, step=0, total_steps=100, finetune_last_epochs=-2, steps_per_epoch=10
    )
    assert early == base
    ft_ep1 = resolve_finetune_loss_config(
        base, step=80, total_steps=100, finetune_last_epochs=-2, steps_per_epoch=10
    )
    assert ft_ep1.bce == 0.0
    assert ft_ep1.iou == pytest.approx(base.iou * 0.5)
    assert ft_ep1.mae == pytest.approx(base.mae * 0.9)

    ft_matting = resolve_finetune_loss_config(
        PixLossConfig.matting(),
        step=90,
        total_steps=100,
        finetune_last_epochs=2,
        steps_per_epoch=10,
        is_matting=True,
    )
    assert ft_matting.mae == pytest.approx(100.0)
    assert ft_matting.ssim == pytest.approx(10.0 * (0.9**2))
