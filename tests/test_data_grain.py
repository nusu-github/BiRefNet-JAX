"""Determinism, augmentation alignment, and Orbax checkpoint tests for ``birefnet_jax.data``."""

import pickle
from pathlib import Path

import grain
import numpy as np
import orbax.checkpoint as ocp
import pytest
from etils import epath
from PIL import Image

from birefnet_jax.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    AugmentConfig,
    JointSegmentationTransform,
    SegmentationDatasetConfig,
    SegmentationDirectorySource,
    apply_segmentation_transforms,
    build_segmentation_dataset,
)
from birefnet_jax.data._source import _normalize_path


def _write_synthetic_dataset(
    root: Path,
    num_samples: int = 12,
    size: tuple[int, int] = (48, 64),
) -> tuple[Path, Path]:
    im_dir = root / "im"
    gt_dir = root / "gt"
    im_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    height, width = size
    for idx in range(num_samples):
        # Distinct deterministic image & mask content per sample.
        rng = np.random.default_rng(1000 + idx)
        img = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
        img[:8, :8, 0] = (idx * 20) % 256

        mask = np.zeros((height, width), dtype=np.uint8)
        x0 = 4 + (idx % 4) * 4
        mask[8 : height - 8, x0 : x0 + width // 3] = 255

        # Mix extensions and casing to test stem pairing.
        img_ext = ".jpg" if idx % 2 == 0 else ".PNG"
        gt_ext = ".png" if idx % 3 == 0 else ".PNG"
        stem = f"sample_{idx:03d}"
        Image.fromarray(img, mode="RGB").save(im_dir / f"{stem}{img_ext}")
        Image.fromarray(mask, mode="L").save(gt_dir / f"{stem}{gt_ext}")

    return im_dir, gt_dir


def test_directory_source_pairing_sorting_pickling_and_validation(tmp_path: Path) -> None:
    im_dir, gt_dir = _write_synthetic_dataset(tmp_path / "ds_a", num_samples=6, size=(32, 40))

    src = SegmentationDirectorySource(im_dir, gt_dir)
    assert isinstance(src, grain.sources.RandomAccessDataSource)
    assert len(src) == 6
    assert src.stems == tuple(f"sample_{i:03d}" for i in range(6))

    rec = src[0]
    assert rec["image"].shape == (32, 40, 3)
    assert rec["image"].dtype == np.uint8
    assert rec["mask"].shape == (32, 40)
    assert rec["mask"].dtype == np.uint8

    # Pickling and deterministic repr for Grain multiprocessing/checkpointing.
    restored = pickle.loads(pickle.dumps(src))
    assert len(restored) == len(src)
    assert repr(restored) == repr(src)
    np.testing.assert_array_equal(restored[2]["mask"], src[2]["mask"])

    with pytest.raises(IndexError):
        _ = src[6]
    with pytest.raises(IndexError):
        _ = src[-1]

    # Multi-directory combination.
    im_dir_b, gt_dir_b = _write_synthetic_dataset(tmp_path / "ds_b", num_samples=4, size=(32, 40))
    combined = SegmentationDirectorySource.from_directories(
        [(im_dir, gt_dir), (im_dir_b, gt_dir_b)]
    )
    assert len(combined) == 10

    # Strict validation rejects unmatched stems and duplicate stems.
    (im_dir / "orphan_image.png").write_bytes((im_dir / "sample_001.PNG").read_bytes())
    with pytest.raises(ValueError, match="stem mismatch"):
        SegmentationDirectorySource(im_dir, gt_dir, strict=True)
    non_strict = SegmentationDirectorySource(im_dir, gt_dir, strict=False)
    assert len(non_strict) == 6
    (im_dir / "orphan_image.png").unlink()

    (im_dir / "sample_000.png").write_bytes((im_dir / "sample_001.PNG").read_bytes())
    with pytest.raises(ValueError, match="Duplicate stem"):
        SegmentationDirectorySource(im_dir, gt_dir)

    with pytest.raises(FileNotFoundError):
        SegmentationDirectorySource(tmp_path / "missing", gt_dir)


def test_augment_determinism_joint_alignment_and_normalization() -> None:
    height, width = 48, 64
    # Asymmetric left-half foreground in both image and mask to verify joint spatial alignment.
    image = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    image[:, : width // 2, :] = np.array([200, 120, 40], dtype=np.uint8)
    mask[:, : width // 2] = 255

    # Validation mode: exact resize + ImageNet normalization, no randomness.
    val_cfg = AugmentConfig(image_size=(24, 32), enable_augment=False)
    out_val = apply_segmentation_transforms(image, mask, val_cfg, np.random.default_rng(0))
    assert out_val["image"].shape == (24, 32, 3)
    assert out_val["image"].dtype == np.float32
    assert out_val["mask"].shape == (24, 32, 1)
    assert out_val["mask"].dtype == np.float32

    expected_fg_rgb = (
        np.array([200.0, 120.0, 40.0], dtype=np.float32) / 255.0
        - np.array(IMAGENET_MEAN, dtype=np.float32)
    ) / np.array(IMAGENET_STD, dtype=np.float32)
    np.testing.assert_allclose(out_val["image"][12, 4], expected_fg_rgb, atol=1e-5)
    assert float(out_val["mask"][12, 4, 0]) == pytest.approx(1.0, abs=1e-5)
    assert float(out_val["mask"][12, 28, 0]) == pytest.approx(0.0, abs=1e-5)

    # Forced horizontal flip keeps foreground image & mask strictly co-located on right half.
    flip_cfg = AugmentConfig(
        image_size=(48, 64),
        enable_augment=True,
        enable_flip=True,
        flip_prob=1.0,
        enable_crop=False,
        enable_rotate=False,
        enable_color_jitter=False,
        enable_pepper_noise=False,
    )
    flipped = apply_segmentation_transforms(image, mask, flip_cfg, np.random.default_rng(7))
    assert float(flipped["mask"][24, 4, 0]) == pytest.approx(0.0, abs=1e-5)
    assert float(flipped["mask"][24, 60, 0]) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(flipped["image"][24, 60], expected_fg_rgb, atol=1e-5)

    # Color jitter + pepper noise must alter image pixels while leaving mask untouched.
    photo_cfg = AugmentConfig(
        image_size=(48, 64),
        enable_augment=True,
        enable_flip=False,
        enable_crop=False,
        enable_rotate=False,
        enable_color_jitter=True,
        enable_pepper_noise=True,
        pepper_noise_ratio=0.05,
    )
    out_photo = apply_segmentation_transforms(image, mask, photo_cfg, np.random.default_rng(13))
    np.testing.assert_allclose(
        out_photo["mask"][..., 0], mask.astype(np.float32) / 255.0, atol=1e-6
    )
    assert not np.allclose(out_photo["image"], flipped["image"][:, ::-1, :])

    # Background synthesis preserves foreground pixels while replacing background pixels.
    bg_cfg = AugmentConfig(
        image_size=(48, 64),
        enable_augment=True,
        enable_background_synthesis=True,
        enable_flip=False,
        enable_crop=False,
        enable_rotate=False,
        enable_color_jitter=False,
        enable_pepper_noise=False,
    )
    out_bg = apply_segmentation_transforms(image, mask, bg_cfg, np.random.default_rng(21))
    np.testing.assert_allclose(out_bg["image"][24, 4], expected_fg_rgb, atol=1e-5)

    # Full pipeline determinism via JointSegmentationTransform.
    full_cfg = AugmentConfig(
        image_size=(32, 32),
        enable_augment=True,
        enable_background_synthesis=True,
        enable_flip=True,
        enable_crop=True,
        enable_rotate=True,
        rotate_prob=1.0,
        enable_color_jitter=True,
        enable_pepper_noise=True,
    )
    xform = JointSegmentationTransform(full_cfg)
    a = xform.random_map({"image": image, "mask": mask}, np.random.default_rng(99))
    b = xform.random_map({"image": image, "mask": mask}, np.random.default_rng(99))
    c = xform.random_map({"image": image, "mask": mask}, np.random.default_rng(100))
    np.testing.assert_array_equal(a["image"], b["image"])
    np.testing.assert_array_equal(a["mask"], b["mask"])
    assert not np.array_equal(a["image"], c["image"])


def test_grain_pipeline_shapes_reproducibility_and_finite_epochs(tmp_path: Path) -> None:
    im_dir, gt_dir = _write_synthetic_dataset(tmp_path / "data", num_samples=10, size=(40, 48))

    cfg = SegmentationDatasetConfig(
        image_dir=im_dir,
        mask_dir=gt_dir,
        batch_size=4,
        seed=123,
        shuffle=True,
        num_epochs=2,
        drop_remainder=True,
        augment=AugmentConfig(
            image_size=(32, 32),
            enable_augment=True,
            enable_crop=True,
            enable_rotate=True,
        ),
        num_threads=2,
        prefetch_buffer_size=4,
    )

    batches_a = list(build_segmentation_dataset(cfg))
    batches_b = list(build_segmentation_dataset(cfg))

    # 10 samples * 2 epochs = 20 records -> 5 batches of size 4.
    assert len(batches_a) == 5
    assert len(batches_b) == 5

    for ba, bb in zip(batches_a, batches_b, strict=True):
        assert ba["image"].shape == (4, 32, 32, 3)
        assert ba["image"].dtype == np.float32
        assert ba["mask"].shape == (4, 32, 32, 1)
        assert ba["mask"].dtype == np.float32
        assert bool(np.all(np.isfinite(ba["image"])))
        assert float(ba["mask"].min()) >= 0.0
        assert float(ba["mask"].max()) <= 1.0
        np.testing.assert_array_equal(ba["image"], bb["image"])
        np.testing.assert_array_equal(ba["mask"], bb["mask"])

    # Changing seed must alter the yielded sequence.
    other_cfg = SegmentationDatasetConfig(
        image_dir=im_dir,
        mask_dir=gt_dir,
        batch_size=4,
        seed=456,
        shuffle=True,
        num_epochs=1,
        drop_remainder=True,
        augment=cfg.augment,
        num_threads=0,
        prefetch_buffer_size=0,
    )
    other_first = next(iter(build_segmentation_dataset(other_cfg)))
    assert not np.array_equal(batches_a[0]["image"], other_first["image"])


def test_grain_pipeline_exact_orbax_checkpoint_resume(tmp_path: Path) -> None:
    im_dir, gt_dir = _write_synthetic_dataset(tmp_path / "data", num_samples=12, size=(40, 40))

    cfg = SegmentationDatasetConfig(
        image_dir=im_dir,
        mask_dir=gt_dir,
        batch_size=3,
        seed=77,
        shuffle=True,
        num_epochs=None,  # Infinite training stream crossing epoch boundaries
        drop_remainder=True,
        augment=AugmentConfig(
            image_size=(32, 32),
            enable_augment=True,
            enable_background_synthesis=True,
            enable_flip=True,
            enable_crop=True,
            enable_rotate=True,
            enable_color_jitter=True,
            enable_pepper_noise=True,
        ),
        num_threads=2,
        prefetch_buffer_size=4,
    )

    ref_iter = iter(build_segmentation_dataset(cfg))
    # Advance 5 steps (crosses epoch boundary: 12 / 3 = 4 batches per epoch).
    for _ in range(5):
        _ = next(ref_iter)

    ckpt_dir = tmp_path / "orbax_ckpt"
    with ocp.CheckpointManager(ckpt_dir) as mngr:
        mngr.save(
            step=5,
            args=ocp.args.Composite(data_iter=grain.checkpoint.CheckpointSave(ref_iter)),
            force=True,
        )
        mngr.wait_until_finished()

    resumed_iter = iter(build_segmentation_dataset(cfg))
    with ocp.CheckpointManager(ckpt_dir) as mngr:
        mngr.restore(
            step=5,
            args=ocp.args.Composite(data_iter=grain.checkpoint.CheckpointRestore(resumed_iter)),
        )

    # Next 6 batches (spanning another epoch boundary) must match bit-for-bit.
    for _ in range(6):
        expected = next(ref_iter)
        actual = next(resumed_iter)
        np.testing.assert_array_equal(actual["image"], expected["image"])
        np.testing.assert_array_equal(actual["mask"], expected["mask"])


def test_directory_source_uses_epath_and_preserves_cloud_uris(tmp_path: Path) -> None:
    im_dir, gt_dir = _write_synthetic_dataset(tmp_path / "epath_ds", num_samples=4, size=(24, 24))
    src = SegmentationDirectorySource(epath.Path(im_dir), epath.Path(gt_dir))
    assert len(src) == 4
    assert all(
        isinstance(im_p, epath.Path) and isinstance(gt_p, epath.Path) for im_p, gt_p in src.pairs
    )
    assert src[0]["image"].shape == (24, 24, 3)

    # Cloud URIs such as gs:// must not be mangled via local Path.resolve().
    gcs_path = _normalize_path("gs://birefnet-bucket/datasets/dis5k/im")
    assert isinstance(gcs_path, epath.Path)
    assert str(gcs_path) == "gs://birefnet-bucket/datasets/dis5k/im"


@pytest.mark.parametrize("shuffle", [False, True])
def test_grain_pipeline_deterministic_process_sharding_disjointness(
    tmp_path: Path,
    shuffle: bool,
) -> None:
    num_samples = 12
    im_dir, gt_dir = _write_synthetic_dataset(
        tmp_path / f"sharded_shuffle_{shuffle}",
        num_samples=num_samples,
        size=(32, 32),
    )
    aug = AugmentConfig(image_size=(32, 32), enable_augment=False)

    def _collect_fingerprints(shard_index: int | None, shard_count: int | None) -> list[bytes]:
        cfg = SegmentationDatasetConfig(
            image_dir=im_dir,
            mask_dir=gt_dir,
            batch_size=1,
            seed=42,
            shuffle=shuffle,
            num_epochs=1,
            drop_remainder=False,
            augment=aug,
            num_threads=0,
            prefetch_buffer_size=0,
            shard_index=shard_index,
            shard_count=shard_count,
        )
        return [batch["image"].tobytes() for batch in build_segmentation_dataset(cfg)]

    full_ids = _collect_fingerprints(None, None)
    shard0_ids = _collect_fingerprints(0, 2)
    shard1_ids = _collect_fingerprints(1, 2)

    assert len(full_ids) == num_samples
    assert len(shard0_ids) == num_samples // 2
    assert len(shard1_ids) == num_samples // 2
    assert set(shard0_ids).isdisjoint(set(shard1_ids))
    assert set(shard0_ids) | set(shard1_ids) == set(full_ids)

    # Sharding config validation rejects inconsistent or out-of-range shard parameters.
    with pytest.raises(ValueError, match="both be set"):
        SegmentationDatasetConfig(image_dir=im_dir, mask_dir=gt_dir, shard_index=0)
    with pytest.raises(ValueError, match="shard_index"):
        SegmentationDatasetConfig(image_dir=im_dir, mask_dir=gt_dir, shard_index=2, shard_count=2)


def test_grain_pipeline_mp_prefetch(tmp_path: Path) -> None:
    im_dir, gt_dir = _write_synthetic_dataset(tmp_path / "mp_data", num_samples=8, size=(32, 32))
    aug = AugmentConfig(image_size=(32, 32), enable_augment=True, enable_flip=True)

    base_cfg = SegmentationDatasetConfig(
        image_dir=im_dir,
        mask_dir=gt_dir,
        batch_size=2,
        seed=17,
        shuffle=True,
        num_epochs=1,
        drop_remainder=True,
        augment=aug,
        num_threads=0,
        prefetch_buffer_size=0,
        worker_count=0,
    )
    mp_cfg = SegmentationDatasetConfig(
        image_dir=im_dir,
        mask_dir=gt_dir,
        batch_size=2,
        seed=17,
        shuffle=True,
        num_epochs=1,
        drop_remainder=True,
        augment=aug,
        num_threads=0,
        prefetch_buffer_size=0,
        worker_count=2,
        per_worker_buffer_size=2,
    )

    ref_batches = [
        {"image": b["image"].copy(), "mask": b["mask"].copy()}
        for b in build_segmentation_dataset(base_cfg)
    ]
    mp_batches = [
        {"image": b["image"].copy(), "mask": b["mask"].copy()}
        for b in build_segmentation_dataset(mp_cfg)
    ]

    assert len(mp_batches) == 4
    assert len(mp_batches) == len(ref_batches)
    for ref, actual in zip(ref_batches, mp_batches, strict=True):
        assert actual["image"].shape == (2, 32, 32, 3)
        assert actual["mask"].shape == (2, 32, 32, 1)
        assert bool(np.all(np.isfinite(actual["image"])))
        np.testing.assert_array_equal(actual["image"], ref["image"])
        np.testing.assert_array_equal(actual["mask"], ref["mask"])
