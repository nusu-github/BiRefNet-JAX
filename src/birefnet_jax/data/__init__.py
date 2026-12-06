"""Deterministic, checkpointable Grain MapDataset and IterDataset segmentation pipelines.

Canonical import path: ``birefnet_jax.data``.
"""

from birefnet_jax.data._augment import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    AugmentConfig,
    JointSegmentationTransform,
    apply_segmentation_transforms,
)
from birefnet_jax.data._pipeline import SegmentationDatasetConfig, build_segmentation_dataset
from birefnet_jax.data._source import DEFAULT_IMAGE_EXTENSIONS, SegmentationDirectorySource

__all__ = [
    "DEFAULT_IMAGE_EXTENSIONS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "AugmentConfig",
    "JointSegmentationTransform",
    "SegmentationDatasetConfig",
    "SegmentationDirectorySource",
    "apply_segmentation_transforms",
    "build_segmentation_dataset",
]
