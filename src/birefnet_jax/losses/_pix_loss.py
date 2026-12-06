"""Composite multi-scale BiRefNet pixel, GDT, and auxiliary classification loss."""

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax

from birefnet_jax.losses._bce_iou import (
    ReductionMode,
    _bilinear_resize_nhwc,
    bce_with_logits_loss,
    contour_loss,
    iou_loss,
    mae_loss,
    mse_loss,
    structure_loss,
    thr_reg_loss,
)
from birefnet_jax.losses._gdt import gdt_loss
from birefnet_jax.losses._ssim import ssim_loss
from birefnet_jax.types import MaskNHWC


@dataclass(frozen=True, slots=True)
class PixLossConfig:
    """Weights and options for BiRefNet multi-scale supervision losses.

    Default weights match BiRefNet DIS5K training (`bce=30.0`, `iou=0.5`, `ssim=10.0`,
    `gdt_weight=1.0`). Zero-weighted terms are skipped during loss evaluation.
    """

    bce: float = 30.0
    iou: float = 0.5
    ssim: float = 10.0
    mae: float = 0.0
    mse: float = 0.0
    reg: float = 0.0
    cnt: float = 0.0
    structure: float = 0.0
    gdt_weight: float = 1.0
    cls_weight: float = 0.0
    pix_loss_lambda: float = 1.0
    iou_reduction: ReductionMode = "mean"

    def __post_init__(self) -> None:
        for name in (
            "bce",
            "iou",
            "ssim",
            "mae",
            "mse",
            "reg",
            "cnt",
            "structure",
            "gdt_weight",
            "cls_weight",
            "pix_loss_lambda",
        ):
            if getattr(self, name) < 0.0:
                msg = f"Loss weight {name!r} must be non-negative, got {getattr(self, name)}."
                raise ValueError(msg)

    @classmethod
    def dis5k(cls) -> "PixLossConfig":
        """Default DIS5K / COD / HRSOD loss weights."""
        return cls()

    @classmethod
    def general(cls) -> "PixLossConfig":
        """General / General-2K loss weights (adds MAE=100.0)."""
        return cls(bce=30.0, iou=0.5, ssim=10.0, mae=100.0)

    @classmethod
    def matting(cls) -> "PixLossConfig":
        """Matting loss weights (disables IoU, adds MAE=100.0)."""
        return cls(bce=30.0, iou=0.0, ssim=10.0, mae=100.0)


def compute_birefnet_loss(
    preds: Sequence[MaskNHWC] | MaskNHWC,
    targets: MaskNHWC,
    *,
    gdt_preds: Sequence[MaskNHWC] = (),
    gdt_labels: Sequence[MaskNHWC] = (),
    cls_logits: Sequence[jax.Array] = (),
    cls_targets: jax.Array | None = None,
    config: PixLossConfig = PixLossConfig(),
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute composite BiRefNet multi-scale pixel, GDT, and optional classification loss.

    Each prediction scale in ``preds`` is bilinearly resized (``align_corners=True``) to match
    ``targets`` spatial dimensions when shapes differ. Pixel losses are summed across scales
    while per-term breakdown entries store the mean contribution across scales.

    Args:
        preds: Non-empty sequence of multi-scale logit masks ``[(B, H_k, W_k, 1), ...]``, or a
            single logit mask ``(B, H, W, 1)``.
        targets: Ground-truth segmentation masks ``(B, H, W, 1)`` with values in ``[0, 1]``.
        gdt_preds: Optional sequence of decoder gradient supervision logit maps.
        gdt_labels: Optional sequence of decoder gradient supervision target maps.
        cls_logits: Optional sequence of auxiliary classification logit arrays ``(B, num_classes)``.
        cls_targets: Optional integer class target indices ``(B,)`` used when ``cls_weight > 0``.
        config: Immutable :class:`PixLossConfig` specifying term weights.

    Returns:
        Tuple ``(total_loss, loss_breakdown)`` where ``total_loss`` is a scalar float32 array and
        ``loss_breakdown`` maps component names to scalar float32 arrays.
    """
    pred_list: tuple[MaskNHWC, ...] = (preds,) if isinstance(preds, jax.Array) else tuple(preds)
    if not pred_list:
        msg = "preds must contain at least one prediction tensor."
        raise ValueError(msg)

    targets_f32 = jnp.clip(targets.astype(jnp.float32), 0.0, 1.0)
    target_hw = (targets_f32.shape[1], targets_f32.shape[2])
    num_scales = float(len(pred_list))
    scale_factor = config.pix_loss_lambda

    total_pix = jnp.array(0.0, dtype=jnp.float32)
    breakdown: dict[str, jax.Array] = {}

    def _accumulate(name: str, term: jax.Array) -> None:
        nonlocal total_pix
        total_pix = total_pix + term
        prev = breakdown.get(name)
        avg_contrib = term / num_scales
        breakdown[name] = avg_contrib if prev is None else prev + avg_contrib

    need_probs = any(
        w > 0.0 for w in (config.iou, config.ssim, config.mae, config.mse, config.reg, config.cnt)
    )

    for pred_lvl in pred_list:
        logits_lvl = _bilinear_resize_nhwc(
            pred_lvl.astype(jnp.float32),
            target_hw,
            align_corners=True,
        )
        if config.bce > 0.0:
            _accumulate(
                "bce", bce_with_logits_loss(logits_lvl, targets_f32) * config.bce * scale_factor
            )
        if config.structure > 0.0:
            _accumulate(
                "structure",
                structure_loss(logits_lvl, targets_f32) * config.structure * scale_factor,
            )

        if need_probs:
            probs_lvl = jax.nn.sigmoid(logits_lvl)
            if config.iou > 0.0:
                _accumulate(
                    "iou",
                    iou_loss(probs_lvl, targets_f32, reduction=config.iou_reduction)
                    * config.iou
                    * scale_factor,
                )
            if config.ssim > 0.0:
                _accumulate("ssim", ssim_loss(probs_lvl, targets_f32) * config.ssim * scale_factor)
            if config.mae > 0.0:
                _accumulate("mae", mae_loss(probs_lvl, targets_f32) * config.mae * scale_factor)
            if config.mse > 0.0:
                _accumulate("mse", mse_loss(probs_lvl, targets_f32) * config.mse * scale_factor)
            if config.reg > 0.0:
                _accumulate("reg", thr_reg_loss(probs_lvl) * config.reg * scale_factor)
            if config.cnt > 0.0:
                _accumulate("cnt", contour_loss(probs_lvl, targets_f32) * config.cnt * scale_factor)

    breakdown["loss_pix"] = total_pix
    total_loss = total_pix

    if gdt_preds or gdt_labels:
        loss_gdt = gdt_loss(gdt_preds, gdt_labels) * config.gdt_weight
        breakdown["loss_gdt"] = loss_gdt
        total_loss = total_loss + loss_gdt

    if config.cls_weight > 0.0 and cls_logits and cls_targets is not None:
        loss_cls = jnp.array(0.0, dtype=jnp.float32)
        for logits_c in cls_logits:
            loss_cls = loss_cls + jnp.mean(
                optax.softmax_cross_entropy_with_integer_labels(
                    logits_c.astype(jnp.float32),
                    cls_targets,
                )
            )
        loss_cls = loss_cls * config.cls_weight
        breakdown["loss_cls"] = loss_cls
        total_loss = total_loss + loss_cls

    breakdown["total_loss"] = total_loss
    return total_loss, breakdown
