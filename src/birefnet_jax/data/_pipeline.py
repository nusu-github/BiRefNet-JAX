"""Checkpointable Grain IterDataset builder for BiRefNet segmentation pipelines."""

from dataclasses import dataclass, field
from pathlib import Path

import grain
import numpy as np

from birefnet_jax.data._augment import AugmentConfig, JointSegmentationTransform
from birefnet_jax.data._source import SegmentationDirectorySource


@dataclass(frozen=True, slots=True)
class SegmentationDatasetConfig:
    """Configuration for building a deterministic, checkpointable Grain segmentation pipeline."""

    image_dir: str | Path
    mask_dir: str | Path
    batch_size: int = 4
    seed: int = 0
    shuffle: bool = True
    num_epochs: int | None = None
    drop_remainder: bool = True
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    num_threads: int = 4
    prefetch_buffer_size: int = 8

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


def build_segmentation_dataset(
    config: SegmentationDatasetConfig,
    *,
    source: grain.sources.RandomAccessDataSource[dict[str, np.ndarray]] | None = None,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    """Build a deterministic, Orbax-checkpointable Grain ``IterDataset`` of NHWC batches.

    Pipeline structure:
    ``RandomAccessDataSource`` -> ``MapDataset.source`` -> ``seed`` -> optional ``shuffle`` ->
    optional ``repeat`` -> ``random_map(JointSegmentationTransform)`` -> ``batch`` ->
    ``to_iter_dataset``.

    Each yielded batch is a dictionary of float32 NumPy arrays:
    - ``"image"``: shape ``(B, H, W, 3)``
    - ``"mask"``: shape ``(B, H, W, 1)``

    The iterator returned by ``iter(dataset)`` is directly compatible with
    ``grain.checkpoint.CheckpointSave`` and ``grain.checkpoint.CheckpointRestore`` inside an
    ``orbax.checkpoint.CheckpointManager``.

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
    if config.num_epochs is None or config.num_epochs > 1:
        ds = ds.repeat(num_epochs=config.num_epochs)

    ds = ds.random_map(JointSegmentationTransform(config.augment))
    ds = ds.batch(batch_size=config.batch_size, drop_remainder=config.drop_remainder)
    read_options = grain.ReadOptions(
        num_threads=config.num_threads,
        prefetch_buffer_size=config.prefetch_buffer_size,
    )
    return ds.to_iter_dataset(read_options=read_options)
