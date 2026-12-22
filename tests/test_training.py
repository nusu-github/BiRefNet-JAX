"""End-to-end tests for BiRefNet-JAX training pipeline, EMA, sharding, and Orbax resume."""

from __future__ import annotations

from typing import TYPE_CHECKING

import chex
import grain
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from flax import nnx
from jax.sharding import AxisType, PartitionSpec
from orbax.checkpoint.experimental import v1 as ocp_v1

from birefnet_jax.backbones import SwinConfig
from birefnet_jax.data import AugmentConfig, SegmentationDatasetConfig, build_segmentation_dataset
from birefnet_jax.losses import PixLossConfig
from birefnet_jax.models import (
    BackboneName,
    BiRefNetConfig,
    DecoderAttentionType,
    MultiScaleInputMode,
)
from birefnet_jax.training import (
    BiRefNetTrainConfig,
    CheckpointConfig,
    EMAConfig,
    GrainIteratorCheckpointable,
    LRScheduleType,
    OptimizerConfig,
    TrainingCheckpointer,
    birefnet_train_step,
    create_data_parallel_sharding,
    create_train_state,
    effective_ema_decay,
    ema_model,
    evaluate_birefnet,
    evaluate_birefnet_step,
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


@pytest.mark.parametrize("use_ocdbt", [True, False])
def test_orbax_composite_checkpoint_save_and_deterministic_resume(
    tmp_path: Path,
    use_ocdbt: bool,
) -> None:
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
    ckpt_dir = tmp_path / f"orbax_ckpts_ocdbt_{use_ocdbt}"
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
            use_ocdbt=use_ocdbt,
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

    two_dev_mesh = create_data_parallel_sharding(
        devices=jax.devices()[: min(2, len(jax.devices()))]
    )
    result = train_birefnet(
        train_cfg,
        train_source=source,
        val_source=source,
        sharding=two_dev_mesh,
    )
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
        ),
        sharding=two_dev_mesh,
    )
    fresh_iter = iter(build_segmentation_dataset(data_cfg, source=source))
    assert isinstance(GrainIteratorCheckpointable(fresh_iter), ocp_v1.StatefulCheckpointable)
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
    resumed = train_birefnet(resume_cfg, train_source=source, sharding=two_dev_mesh)
    assert resumed.final_step == 4
    assert [s for s, _ in resumed.loss_history] == [3, 4]


def test_data_parallel_mesh_1_vs_n_device_explicit_spmd_numerical_parity() -> None:
    all_devs = jax.devices()
    assert len(all_devs) >= 2, "Expected virtual multi-CPU topology via jax_num_cpu_devices"

    mesh_n = create_data_parallel_sharding(devices=all_devs)
    mesh_1 = create_data_parallel_sharding(devices=all_devs[:1])
    assert mesh_n.num_devices == len(all_devs)
    assert mesh_n.is_explicit is True
    assert mesh_n.mesh.axis_types == (AxisType.Explicit,)

    auto_mesh = create_data_parallel_sharding(devices=all_devs[:2], explicit=False)
    assert auto_mesh.is_explicit is False
    assert auto_mesh.mesh.axis_types == (AxisType.Auto,)

    global_bs = mesh_n.num_devices
    raw_images, raw_masks = _synthetic_batch(batch_size=global_bs, size=64)
    # Vary each sample across the batch so cross-device reductions are non-trivial.
    scales = jnp.linspace(0.7, 1.3, global_bs, dtype=jnp.float32)[:, None, None, None]
    batch_np = {
        "image": np.asarray(raw_images * scales),
        "mask": np.asarray(raw_masks),
    }

    sharded_n = mesh_n.shard_batch(batch_np)
    sharded_1 = mesh_1.shard_batch(batch_np)
    assert sharded_n["image"].shape == (global_bs, 64, 64, 3)
    assert jax.typeof(sharded_n["image"]).sharding.spec == PartitionSpec("data", None, None, None)
    assert jax.typeof(sharded_n["image"]).sharding.mesh.axis_types == (AxisType.Explicit,)
    assert len(sharded_n["image"].addressable_shards) == mesh_n.num_devices
    assert all(s.data.shape == (1, 64, 64, 3) for s in sharded_n["image"].addressable_shards)

    local_sharded = mesh_n.shard_process_local_batch(
        {
            "image": batch_np["image"],
            "weight": np.asarray(1.0, dtype=np.float32),
        }
    )
    assert jax.typeof(local_sharded["image"]).sharding.spec == PartitionSpec(
        "data", None, None, None
    )
    assert jax.typeof(local_sharded["weight"]).sharding.spec == PartitionSpec()

    fast_spmd_model = BiRefNetConfig(
        backbone=BackboneName.SWIN_V1_T,
        backbone_config=SwinConfig(
            embed_dim=16,
            depths=(1, 1, 1, 1),
            num_heads=(2, 2, 4, 4),
            window_size=4,
            mlp_ratio=2.0,
            drop_path_rate=0.0,
        ),
        mul_scl_ipt=MultiScaleInputMode.NONE,
        cxt_num=0,
        dec_att=DecoderAttentionType.NONE,
    )
    cfg = BiRefNetTrainConfig(
        model=fast_spmd_model,
        loss=PixLossConfig(bce=5.0, iou=0.5, ssim=0.0, gdt_weight=0.5),
        optimizer=OptimizerConfig(
            learning_rate=2e-3,
            eps=1e-5,
            schedule=LRScheduleType.CONSTANT,
            grad_clip_norm=5.0,
        ),
        ema=EMAConfig(enabled=True, decay=0.9),
        num_steps=3,
        seed=31,
    )
    state_1 = create_train_state(cfg, sharding=mesh_1)
    state_n = create_train_state(cfg, sharding=mesh_n)

    for step in range(1, 4):
        decay = effective_ema_decay(cfg.ema, step)
        m1, state_1.ema_state = birefnet_train_step(
            state_1.model,
            state_1.optimizer,
            state_1.ema_state,
            sharded_1["image"],
            sharded_1["mask"],
            loss_config=cfg.loss,
            ema_decay=decay,
        )
        mn, state_n.ema_state = birefnet_train_step(
            state_n.model,
            state_n.optimizer,
            state_n.ema_state,
            sharded_n["image"],
            sharded_n["mask"],
            loss_config=cfg.loss,
            ema_decay=decay,
        )
        np.testing.assert_allclose(float(mn.total_loss), float(m1.total_loss), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(float(mn.grad_norm), float(m1.grad_norm), rtol=1e-4, atol=1e-4)

    for p1, pn in zip(
        jax.tree.leaves(nnx.state(state_1.model, (nnx.Param, nnx.BatchStat))),
        jax.tree.leaves(nnx.state(state_n.model, (nnx.Param, nnx.BatchStat))),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(pn), np.asarray(p1), rtol=1e-4, atol=1e-4)

    assert state_1.ema_state is not None
    assert state_n.ema_state is not None
    for e1, en in zip(
        jax.tree.leaves(state_1.ema_state),
        jax.tree.leaves(state_n.ema_state),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(en), np.asarray(e1), rtol=1e-4, atol=1e-4)

    probs_1 = evaluate_birefnet_step(state_1.model, sharded_1["image"])
    probs_n = evaluate_birefnet_step(state_n.model, sharded_n["image"])
    assert probs_n.shape == (global_bs, 64, 64, 1)
    assert jax.typeof(probs_n).sharding.spec == PartitionSpec("data", None, None, None)
    np.testing.assert_allclose(np.asarray(probs_n), np.asarray(probs_1), rtol=1e-4, atol=1e-5)


def test_cross_mesh_resharded_orbax_checkpoint_resume_parity(tmp_path: Path) -> None:
    all_devs = jax.devices()
    if len(all_devs) < 4:
        pytest.skip("Requires >= 4 virtual CPU devices for 2->4 mesh resharding test.")

    mesh_2 = create_data_parallel_sharding(devices=all_devs[:2])
    mesh_4 = create_data_parallel_sharding(devices=all_devs[:4])

    source = _SyntheticSegSource(count=16, size=64)
    data_cfg = SegmentationDatasetConfig(
        image_dir=tmp_path,
        mask_dir=tmp_path,
        batch_size=4,
        seed=13,
        shuffle=True,
        num_epochs=None,
        augment=AugmentConfig(image_size=(64, 64), enable_augment=False),
        num_threads=0,
        prefetch_buffer_size=0,
    )
    fast_reshard_model = BiRefNetConfig(
        backbone=BackboneName.SWIN_V1_T,
        backbone_config=SwinConfig(
            embed_dim=16,
            depths=(1, 1, 1, 1),
            num_heads=(2, 2, 4, 4),
            window_size=4,
            mlp_ratio=2.0,
            drop_path_rate=0.0,
        ),
        mul_scl_ipt=MultiScaleInputMode.NONE,
        cxt_num=0,
        dec_att=DecoderAttentionType.NONE,
    )
    base_kwargs = {
        "model": fast_reshard_model,
        "loss": PixLossConfig(bce=5.0, iou=0.5, ssim=0.0, gdt_weight=0.5),
        "optimizer": OptimizerConfig(
            learning_rate=1e-3,
            eps=1e-5,
            schedule=LRScheduleType.MULTISTEP,
            decay_milestones=(2,),
            decay_rate=0.5,
        ),
        "ema": EMAConfig(enabled=True, decay=0.95),
        "train_data": data_cfg,
        "eval_interval_steps": 0,
        "seed": 29,
    }

    # Reference: uninterrupted 4-step training on 2-device mesh.
    ref_cfg = BiRefNetTrainConfig(
        **base_kwargs,  # type: ignore[arg-type]
        checkpoint=CheckpointConfig(
            directory=tmp_path / "ref_ckpts",
            save_interval_steps=10,
            enable_async=False,
            resume=False,
            use_ocdbt=False,
        ),
        num_steps=4,
    )
    ref_res = train_birefnet(ref_cfg, train_source=source, sharding=mesh_2)

    # Split run: steps 1..2 on 2-device mesh -> save -> restore & run steps 3..4 on 4-device mesh.
    split_ckpt_dir = tmp_path / "reshard_ckpts"
    part1_cfg = BiRefNetTrainConfig(
        **base_kwargs,  # type: ignore[arg-type]
        checkpoint=CheckpointConfig(
            directory=split_ckpt_dir,
            save_interval_steps=2,
            enable_async=False,
            resume=True,
            use_ocdbt=False,
        ),
        num_steps=2,
    )
    part1_res = train_birefnet(part1_cfg, train_source=source, sharding=mesh_2)
    assert part1_res.final_step == 2

    part2_cfg = BiRefNetTrainConfig(
        **base_kwargs,  # type: ignore[arg-type]
        checkpoint=CheckpointConfig(
            directory=split_ckpt_dir,
            save_interval_steps=2,
            enable_async=False,
            resume=True,
            use_ocdbt=False,
        ),
        num_steps=4,
    )
    part2_res = train_birefnet(part2_cfg, train_source=source, sharding=mesh_4)
    assert part2_res.final_step == 4

    ref_losses = [loss for _, loss in ref_res.loss_history]
    split_losses = [
        *(loss for _, loss in part1_res.loss_history),
        *(loss for _, loss in part2_res.loss_history),
    ]
    np.testing.assert_allclose(split_losses, ref_losses, rtol=1e-4, atol=1e-4)

    for ref_leaf, resharded_leaf in zip(
        jax.tree.leaves(nnx.state(ref_res.train_state.model, (nnx.Param, nnx.BatchStat))),
        jax.tree.leaves(nnx.state(part2_res.train_state.model, (nnx.Param, nnx.BatchStat))),
        strict=True,
    ):
        assert resharded_leaf.sharding.is_equivalent_to(mesh_4.replicated, resharded_leaf.ndim)
        np.testing.assert_allclose(
            np.asarray(resharded_leaf), np.asarray(ref_leaf), rtol=1e-4, atol=1e-4
        )


def test_grad_accum_steps_updates_every_k_steps_and_reduces_loss() -> None:
    with pytest.raises(ValueError, match="grad_accum_steps"):
        OptimizerConfig(grad_accum_steps=0)

    cfg = BiRefNetTrainConfig(
        model=_tiny_model_config(),
        loss=PixLossConfig(bce=10.0, iou=0.5, ssim=0.0, gdt_weight=0.5),
        optimizer=OptimizerConfig(
            learning_rate=3e-3,
            weight_decay=1e-4,
            schedule=LRScheduleType.CONSTANT,
            grad_clip_norm=5.0,
            grad_accum_steps=2,
        ),
        ema=EMAConfig(enabled=False),
        num_steps=16,
        seed=23,
    )
    state = create_train_state(cfg)
    images, masks = _synthetic_batch(batch_size=2, size=64)

    losses: list[float] = []
    for step in range(1, 17):
        params_before = [
            np.asarray(leaf).copy() for leaf in jax.tree.leaves(nnx.state(state.model, nnx.Param))
        ]
        metrics, state.ema_state = birefnet_train_step(
            state.model,
            state.optimizer,
            state.ema_state,
            images,
            masks,
            loss_config=cfg.loss,
            ema_decay=0.0,
        )
        losses.append(float(metrics.total_loss))
        assert bool(jnp.isfinite(metrics.total_loss))
        assert bool(jnp.isfinite(metrics.grad_norm))

        params_after = [
            np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(state.model, nnx.Param))
        ]
        changed = any(
            not np.array_equal(before, after)
            for before, after in zip(params_before, params_after, strict=True)
        )
        if step % 2 == 1:
            assert not changed, f"Weights should not update on micro-step {step}"
        else:
            assert changed, f"Weights should update on accumulation step {step}"

    assert losses[-1] < losses[0] * 0.7


def test_train_birefnet_emits_xprof_trace_artifacts(tmp_path: Path) -> None:
    source = _SyntheticSegSource(count=8, size=64)
    aug = AugmentConfig(image_size=(64, 64), enable_augment=False)
    data_cfg = SegmentationDatasetConfig(
        image_dir=tmp_path,
        mask_dir=tmp_path,
        batch_size=2,
        seed=3,
        shuffle=False,
        num_epochs=None,
        augment=aug,
        num_threads=0,
        prefetch_buffer_size=0,
    )
    trace_dir = tmp_path / "xprof_trace"
    cfg = BiRefNetTrainConfig(
        model=_tiny_model_config(),
        loss=PixLossConfig(bce=5.0, iou=0.5, ssim=0.0, gdt_weight=0.5),
        optimizer=OptimizerConfig(learning_rate=1e-3, grad_accum_steps=1),
        ema=EMAConfig(enabled=False),
        checkpoint=CheckpointConfig(
            directory=tmp_path / "trace_ckpts",
            save_interval_steps=2,
            enable_async=False,
            resume=False,
            use_ocdbt=False,
        ),
        train_data=data_cfg,
        num_steps=2,
        eval_interval_steps=0,
        seed=7,
    )

    two_dev_mesh = create_data_parallel_sharding(
        devices=jax.devices()[: min(2, len(jax.devices()))]
    )
    result = train_birefnet(
        cfg,
        train_source=source,
        sharding=two_dev_mesh,
        trace_dir=trace_dir,
    )
    assert result.final_step == 2
    trace_files = [p for p in trace_dir.rglob("*") if p.is_file()]
    assert trace_files, f"Expected XProf trace files under {trace_dir}"
    assert any(
        p.name.endswith(".xplane.pb") or p.name.endswith(".trace.json.gz") for p in trace_files
    )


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
            "grad_accum_steps": 4,
            "backbone_lr_scale": 0.1,
            "freeze_backbone": False,
        },
        "ema": {"enabled": True, "decay": 0.995, "warmup_steps": 10},
        "checkpoint": {
            "directory": str(tmp_path / "ckpts"),
            "save_interval_steps": 25,
            "use_ocdbt": False,
        },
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
    assert loaded.optimizer.grad_accum_steps == 4
    assert loaded.optimizer.backbone_lr_scale == pytest.approx(0.1)
    assert loaded.checkpoint.use_ocdbt is False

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


def test_no_retracing_across_eval_intervals_and_finetune_loss_decay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import birefnet_jax.training._steps as steps_mod
    from birefnet_jax.losses import compute_birefnet_loss

    # 1. EMA warmup scales inversely with configured warmup_steps.
    d10 = float(effective_ema_decay(EMAConfig(decay=0.999, warmup_steps=10), step=5))
    d100 = float(effective_ema_decay(EMAConfig(decay=0.999, warmup_steps=100), step=5))
    assert d10 == pytest.approx(6.0 / 15.0)
    assert d100 == pytest.approx(6.0 / 105.0)
    assert d100 < d10

    # 2. Pure JIT loss with chex.assert_max_traces(n=1) across decaying fine-tuning PixLossConfig.
    preds = (jnp.ones((2, 16, 16, 1), dtype=jnp.float32) * 0.5,)
    targets = jnp.zeros((2, 16, 16, 1), dtype=jnp.float32)

    @jax.jit
    @chex.assert_max_traces(n=1)
    def _traced_finetune_loss(cfg: PixLossConfig) -> jax.Array:
        loss, _ = compute_birefnet_loss(preds, targets, config=cfg)
        return loss

    base_loss_cfg = PixLossConfig.general()
    ft1 = resolve_finetune_loss_config(
        base_loss_cfg, step=70, total_steps=100, finetune_last_epochs=3, steps_per_epoch=10
    )
    ft2 = resolve_finetune_loss_config(
        base_loss_cfg, step=80, total_steps=100, finetune_last_epochs=3, steps_per_epoch=10
    )
    ft3 = resolve_finetune_loss_config(
        base_loss_cfg, step=90, total_steps=100, finetune_last_epochs=3, steps_per_epoch=10
    )
    l1 = float(_traced_finetune_loss(ft1))
    l2 = float(_traced_finetune_loss(ft2))
    l3 = float(_traced_finetune_loss(ft3))
    assert l1 > l2 > l3 > 0.0

    # 3. Repeated evaluate_birefnet calls (including EMA clones) trace _eval_forward_graphdef once.
    cfg = BiRefNetTrainConfig(
        model=_tiny_model_config(),
        loss=ft1,
        optimizer=OptimizerConfig(learning_rate=1e-3, grad_clip_norm=None),
        ema=EMAConfig(enabled=True, decay=0.95),
        num_steps=3,
        seed=51,
    )
    mesh_1 = create_data_parallel_sharding(devices=jax.devices()[:1])
    state = create_train_state(cfg, sharding=mesh_1)
    images, masks = _synthetic_batch(batch_size=2, size=64)
    val_batches = [{"image": np.asarray(images), "mask": np.asarray(masks)}]

    orig_eval_fwd = steps_mod._eval_forward_graphdef
    trace_calls = 0

    def _counted_eval_fwd(*args: object, **kwargs: object) -> jax.Array:
        nonlocal trace_calls
        trace_calls += 1
        return orig_eval_fwd(*args, **kwargs)  # type: ignore[arg-type]

    fresh_cached_eval = jax.jit(_counted_eval_fwd, static_argnums=(0,))
    monkeypatch.setattr(steps_mod, "_eval_probs_from_graphdef", fresh_cached_eval)

    _ = evaluate_birefnet(state.model, val_batches, use_ema_state=state.ema_state, sharding=mesh_1)
    _ = evaluate_birefnet(state.model, val_batches, use_ema_state=state.ema_state, sharding=mesh_1)
    _ = evaluate_birefnet(state.model, val_batches, use_ema_state=None, sharding=mesh_1)
    assert trace_calls == 1
