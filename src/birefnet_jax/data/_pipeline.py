"""Checkpointable Grain IterDataset builder for BiRefNet segmentation pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import grain
import jax

from birefnet_jax.data._augment import AugmentConfig, JointSegmentationTransform
from birefnet_jax.data._source import SegmentationDirectorySource

if TYPE_CHECKING:
    import numpy as np
    from etils import epath


@dataclass(frozen=True, slots=True)
class SegmentationDatasetConfig:
    """Configuration for building a deterministic, checkpointable Grain segmentation pipeline.

    Attributes:
        image_dir: Directory (local path or ``gs://`` URI) containing RGB input images.
        mask_dir: Directory (local path or ``gs://`` URI) containing grayscale ground-truth masks.
        batch_size: Per-process batch size.
        seed: Deterministic RNG seed for shuffling and augmentation.
        shuffle: Whether to deterministically shuffle samples per epoch.
        num_epochs: Number of epochs (``None`` repeats indefinitely).
        drop_remainder: Whether to drop the trailing partial batch.
        augment: Frozen :class:`AugmentConfig` controlling spatial/photometric transforms.
        num_threads: Background reader threads passed to ``grain.ReadOptions``.
        prefetch_buffer_size: In-process read buffer size passed to ``grain.ReadOptions``.
        shard_by_process: When ``True`` and ``jax.process_count() > 1``, deterministically
            shards the dataset across JAX processes so each host processes a disjoint slice.
        worker_count: Number of Grain multiprocessing prefetch workers (``0`` disables
            ``mp_prefetch``).
        per_worker_buffer_size: Prefetch buffer depth per worker when ``worker_count > 0``.
        shard_index: Optional explicit shard index overriding ``jax.process_index()``.
        shard_count: Optional explicit shard count overriding ``jax.process_count()``.
    """

    image_dir: epath.PathLike
    mask_dir: epath.PathLike
    batch_size: int = 4
    seed: int = 0
    shuffle: bool = True
    num_epochs: int | None = None
    drop_remainder: bool = True
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    num_threads: int = 4
    prefetch_buffer_size: int = 8
    shard_by_process: bool = True
    worker_count: int = 0
    per_worker_buffer_size: int = 2
    shard_index: int | None = None
    shard_count: int | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            msg = f"batch_size must be positive, got {self.batch_size}."
            raise ValueError(msg)
        if self.num_epochs is not None and self.num_epochs <= 0:
            msg = f"num_epochs must be positive or None, got {self.num_epochs}."
            raise ValueError(msg)
        if self.num_threads < 0:
            msg = f"num_threads must be non-negative, got {self.num_threads}."
            raise ValueError(msg)
        if self.prefetch_buffer_size < 0:
            msg = f"prefetch_buffer_size must be non-negative, got {self.prefetch_buffer_size}."
            raise ValueError(msg)
        if self.worker_count < 0:
            msg = f"worker_count must be non-negative, got {self.worker_count}."
            raise ValueError(msg)
        if self.per_worker_buffer_size <= 0:
            msg = f"per_worker_buffer_size must be positive, got {self.per_worker_buffer_size}."
            raise ValueError(msg)
        if (self.shard_index is None) != (self.shard_count is None):
            msg = "shard_index and shard_count must either both be set or both be None."
            raise ValueError(msg)
        if self.shard_index is not None and self.shard_count is not None:
            if self.shard_count < 1:
                msg = f"shard_count must be >= 1, got {self.shard_count}."
                raise ValueError(msg)
            if not (0 <= self.shard_index < self.shard_count):
                msg = (
                    f"shard_index must satisfy 0 <= shard_index < shard_count "
                    f"({self.shard_count}), got {self.shard_index}."
                )
                raise ValueError(msg)


def _resolve_shard_spec(config: SegmentationDatasetConfig) -> tuple[int, int]:
    """Return ``(shard_index, shard_count)`` for multi-host or explicit dataset sharding."""
    if config.shard_index is not None and config.shard_count is not None:
        return config.shard_index, config.shard_count
    if config.shard_by_process and jax.process_count() > 1:
        return jax.process_index(), jax.process_count()
    return 0, 1


def build_segmentation_dataset(
    config: SegmentationDatasetConfig,
    *,
    source: grain.sources.RandomAccessDataSource[dict[str, np.ndarray]] | None = None,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    """Build a deterministic, Orbax-checkpointable Grain ``IterDataset`` of NHWC batches.

    Pipeline structure:
    ``RandomAccessDataSource`` -> ``MapDataset.source`` -> ``seed`` -> optional ``shuffle`` ->
    optional per-process ``slice`` -> optional ``repeat`` ->
    ``random_map(JointSegmentationTransform)`` -> ``batch`` -> ``to_iter_dataset`` ->
    optional ``mp_prefetch``.

    Each yielded batch is a dictionary of float32 NumPy arrays:
    - ``"image"``: shape ``(B, H, W, 3)``
    - ``"mask"``: shape ``(B, H, W, 1)``

    The iterator returned by ``iter(dataset)`` is directly compatible with
    :class:`birefnet_jax.training.GrainIteratorCheckpointable` inside Orbax v1 checkpointing.

    Args:
        config: Immutable :class:`SegmentationDatasetConfig`.
        source: Optional custom :class:`grain.sources.RandomAccessDataSource` overriding
            ``config.image_dir`` / ``config.mask_dir`` (useful for multi-directory sources or
            in-memory test fakes).

    Returns:
        Configured :class:`grain.IterDataset` yielding batched NHWC float32 dicts.
    """
    data_source = (
        source
        if source is not None
        else SegmentationDirectorySource(config.image_dir, config.mask_dir)
    )

    ds: grain.MapDataset[dict[str, np.ndarray]] = grain.MapDataset.source(data_source).seed(
        seed=config.seed
    )
    if config.shuffle:
        ds = ds.shuffle()

    shard_index, shard_count = _resolve_shard_spec(config)
    if shard_count > 1:
        ds = ds.slice(slice(shard_index, None, shard_count))

    if config.num_epochs is None or config.num_epochs > 1:
        ds = ds.repeat(num_epochs=config.num_epochs)

    ds = ds.random_map(JointSegmentationTransform(config.augment))
    ds = ds.batch(batch_size=config.batch_size, drop_remainder=config.drop_remainder)
    read_options = grain.ReadOptions(
        num_threads=config.num_threads,
        prefetch_buffer_size=config.prefetch_buffer_size,
    )
    iter_ds = ds.to_iter_dataset(read_options=read_options)
    if config.worker_count > 0:
        iter_ds = iter_ds.mp_prefetch(
            grain.MultiprocessingOptions(
                num_workers=config.worker_count,
                per_worker_buffer_size=config.per_worker_buffer_size,
            )
        )
    return iter_ds
