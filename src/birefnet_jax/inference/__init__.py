"""High-resolution BiRefNet inference, preprocessing, and blur-fusion foreground estimation.

Canonical import path: ``birefnet_jax.inference``.
"""

from birefnet_jax.inference._foreground import (
    apply_alpha_cutout,
    estimate_foreground_blur_fusion,
)
from birefnet_jax.inference._predictor import BiRefNetPredictor, PredictorConfig
from birefnet_jax.inference._preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_image_rgb,
    postprocess_mask,
    preprocess_batch,
    preprocess_image,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "BiRefNetPredictor",
    "PredictorConfig",
    "apply_alpha_cutout",
    "estimate_foreground_blur_fusion",
    "load_image_rgb",
    "postprocess_mask",
    "preprocess_batch",
    "preprocess_image",
]
