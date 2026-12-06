"""Pure-functional segmentation losses and DIS/matting evaluation metrics.

Canonical import path: ``birefnet_jax.losses``.
"""

from birefnet_jax.losses._bce_iou import (
    bce_with_logits_loss,
    contour_loss,
    iou_loss,
    mae_loss,
    mse_loss,
    structure_loss,
    thr_reg_loss,
)
from birefnet_jax.losses._gdt import gdt_loss, laplacian_edge_map
from birefnet_jax.losses._metrics import (
    EMeasureResult,
    FMeasureResult,
    SegmentationMetrics,
    e_measure,
    evaluate_mask_pair,
    f_measure,
    iou_metric,
    mae_metric,
    s_measure,
)
from birefnet_jax.losses._pix_loss import PixLossConfig, compute_birefnet_loss
from birefnet_jax.losses._ssim import ssim_loss

__all__ = [
    "EMeasureResult",
    "FMeasureResult",
    "PixLossConfig",
    "SegmentationMetrics",
    "bce_with_logits_loss",
    "compute_birefnet_loss",
    "contour_loss",
    "e_measure",
    "evaluate_mask_pair",
    "f_measure",
    "gdt_loss",
    "iou_loss",
    "iou_metric",
    "laplacian_edge_map",
    "mae_loss",
    "mae_metric",
    "mse_loss",
    "s_measure",
    "ssim_loss",
    "structure_loss",
    "thr_reg_loss",
]
