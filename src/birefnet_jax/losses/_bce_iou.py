"""Pixel-wise segmentation losses (BCE, IoU, MAE, MSE, contour, regularizer, structure) in JAX."""

from typing import Literal

import jax
import jax.numpy as jnp
import optax

from birefnet_jax.types import MaskNHWC

type ReductionMode = Literal["mean", "sum"]


def _bilinear_resize_nhwc(
    x: jax.Array,
    target_hw: tuple[int, int],
    *,
    align_corners: bool = True,
) -> jax.Array:
    """Resize an NHWC tensor ``[B, H, W, C]`` to ``target_hw = (H_out, W_out)``.

    When ``align_corners=True``, matches ``torch.nn.functional.interpolate(..., mode='bilinear',
    align_corners=True)`` using exact separable gather and linear interpolation along height then
    width. When ``align_corners=False``, delegates to ``jax.image.resize``.

    Args:
        x: 4D NHWC tensor of shape ``(B, H_in, W_in, C)``.
        target_hw: Target spatial size ``(H_out, W_out)`` with positive integers.
        align_corners: Whether corner pixel centers are aligned between input and output grids.

    Returns:
        Resized tensor of shape ``(B, H_out, W_out, C)`` with the same dtype as ``x``.
    """
    if x.ndim != 4:
        msg = f"Expected 4D NHWC tensor, got shape {x.shape}."
        raise ValueError(msg)

    in_h, in_w = x.shape[1], x.shape[2]
    out_h, out_w = target_hw
    if out_h <= 0 or out_w <= 0:
        msg = f"Target spatial size must be positive, got {target_hw}."
        raise ValueError(msg)
    if (in_h, in_w) == (out_h, out_w):
        return x

    if not align_corners:
        return jax.image.resize(
            x,
            shape=(x.shape[0], out_h, out_w, x.shape[3]),
            method="bilinear",
            antialias=False,
        )

    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)

    if out_h == 1 or in_h == 1:
        y_coords = jnp.zeros((out_h,), dtype=jnp.float32)
    else:
        y_coords = jnp.linspace(0.0, float(in_h - 1), out_h, dtype=jnp.float32)
    y0 = jnp.floor(y_coords).astype(jnp.int32)
    y1 = jnp.minimum(y0 + 1, in_h - 1)
    wy = (y_coords - y0.astype(jnp.float32))[None, :, None, None]
    interp_h = (1.0 - wy) * x_f32[:, y0, :, :] + wy * x_f32[:, y1, :, :]

    if out_w == 1 or in_w == 1:
        x_coords = jnp.zeros((out_w,), dtype=jnp.float32)
    else:
        x_coords = jnp.linspace(0.0, float(in_w - 1), out_w, dtype=jnp.float32)
    x0 = jnp.floor(x_coords).astype(jnp.int32)
    x1 = jnp.minimum(x0 + 1, in_w - 1)
    wx = (x_coords - x0.astype(jnp.float32))[None, None, :, None]
    out = (1.0 - wx) * interp_h[:, :, x0, :] + wx * interp_h[:, :, x1, :]
    return out.astype(orig_dtype)


def bce_with_logits_loss(logits: MaskNHWC, targets: MaskNHWC) -> jax.Array:
    """Numerically stable binary cross-entropy loss on raw logits.

    Computes ``mean(max(z, 0) - z * y + log(1 + exp(-|z|)))`` in float32.

    Args:
        logits: Unnormalized logit predictions of shape ``(B, H, W, 1)``.
        targets: Target masks in ``[0, 1]`` of the same shape as ``logits``.

    Returns:
        Scalar float32 mean binary cross-entropy loss.
    """
    logits_f32 = logits.astype(jnp.float32)
    targets_f32 = targets.astype(jnp.float32)
    return jnp.mean(optax.sigmoid_binary_cross_entropy(logits_f32, targets_f32))


def iou_loss(
    preds: MaskNHWC,
    targets: MaskNHWC,
    *,
    eps: float = 1e-7,
    reduction: ReductionMode = "mean",
) -> jax.Array:
    """Soft Intersection-over-Union loss on probability maps.

    For each sample ``i`` in the batch, computes:
    ``1 - (sum(p_i * y_i) + eps) / (sum(p_i) + sum(y_i) - sum(p_i * y_i) + eps)``.

    Args:
        preds: Predicted probabilities in ``[0, 1]`` of shape ``(B, H, W, C)``.
        targets: Target masks in ``[0, 1]`` of shape ``(B, H, W, C)``.
        eps: Positive smoothing constant preventing division by zero on empty masks.
        reduction: Batch aggregation mode: ``"mean"`` (batch-size invariant) or ``"sum"``.

    Returns:
        Scalar float32 IoU loss.
    """
    preds_f32 = preds.astype(jnp.float32)
    targets_f32 = targets.astype(jnp.float32)
    spatial_axes = tuple(range(1, preds_f32.ndim))
    intersection = jnp.sum(preds_f32 * targets_f32, axis=spatial_axes)
    union = jnp.sum(preds_f32 + targets_f32, axis=spatial_axes) - intersection
    per_sample_loss = 1.0 - (intersection + eps) / (union + eps)
    if reduction == "mean":
        return jnp.mean(per_sample_loss)
    if reduction == "sum":
        return jnp.sum(per_sample_loss)
    msg = f"Unsupported reduction mode: {reduction!r}. Expected 'mean' or 'sum'."
    raise ValueError(msg)


def mae_loss(preds: MaskNHWC, targets: MaskNHWC) -> jax.Array:
    """Mean absolute error (L1) loss on probability maps.

    Args:
        preds: Predicted probabilities in ``[0, 1]`` of shape ``(B, H, W, C)``.
        targets: Target masks in ``[0, 1]`` of shape ``(B, H, W, C)``.

    Returns:
        Scalar float32 mean absolute error.
    """
    return jnp.mean(jnp.abs(preds.astype(jnp.float32) - targets.astype(jnp.float32)))


def mse_loss(preds: MaskNHWC, targets: MaskNHWC) -> jax.Array:
    """Mean squared error (L2) loss on probability maps.

    Args:
        preds: Predicted probabilities in ``[0, 1]`` of shape ``(B, H, W, C)``.
        targets: Target masks in ``[0, 1]`` of shape ``(B, H, W, C)``.

    Returns:
        Scalar float32 mean squared error.
    """
    diff = preds.astype(jnp.float32) - targets.astype(jnp.float32)
    return jnp.mean(diff * diff)


def thr_reg_loss(preds: MaskNHWC) -> jax.Array:
    """Binarization threshold regularization loss encouraging crisp ``{0, 1}`` probabilities.

    Computes ``mean(1 - (p^2 + (p - 1)^2)) = mean(2 * p * (1 - p))``.

    Args:
        preds: Predicted probabilities in ``[0, 1]`` of shape ``(B, H, W, C)``.

    Returns:
        Scalar float32 regularization loss in ``[0, 0.5]``.
    """
    preds_f32 = preds.astype(jnp.float32)
    return jnp.mean(1.0 - (preds_f32**2 + (preds_f32 - 1.0) ** 2))


def contour_loss(
    preds: MaskNHWC,
    targets: MaskNHWC,
    *,
    weight: float = 10.0,
    eps: float = 1e-8,
) -> jax.Array:
    """Active contour loss combining boundary length and region fidelity.

    Args:
        preds: Predicted probabilities in ``[0, 1]`` of shape ``(B, H, W, C)`` with ``H, W >= 3``.
        targets: Target masks in ``[0, 1]`` of shape ``(B, H, W, C)``.
        weight: Scaling factor applied to the contour length term.
        eps: Positive constant inside ``sqrt`` to keep gradients finite at zero gradients.

    Returns:
        Scalar float32 active contour loss.
    """
    preds_f32 = preds.astype(jnp.float32)
    targets_f32 = targets.astype(jnp.float32)

    delta_r = preds_f32[:, 1:, :, :] - preds_f32[:, :-1, :, :]
    delta_c = preds_f32[:, :, 1:, :] - preds_f32[:, :, :-1, :]
    delta_r_sq = delta_r[:, 1:, :-2, :] ** 2
    delta_c_sq = delta_c[:, :-2, 1:, :] ** 2
    length = jnp.mean(jnp.sqrt(jnp.abs(delta_r_sq + delta_c_sq) + eps))

    region_in = jnp.mean(preds_f32 * (targets_f32 - 1.0) ** 2)
    region_out = jnp.mean((1.0 - preds_f32) * (targets_f32**2))
    return weight * length + region_in + region_out


def structure_loss(
    logits: MaskNHWC,
    targets: MaskNHWC,
    *,
    pool_size: int = 31,
) -> jax.Array:
    """Boundary-weighted BCE + weighted IoU structure loss on raw logits.

    Computes local boundary importance weights
    ``w = 1 + 5 * |avg_pool2d(targets, pool_size, stride=1, pad=pool_size//2) - targets|``
    (zero-padded average pooling with ``count_include_pad=True``), then averages per-sample
    weighted binary cross-entropy and weighted IoU loss.

    Args:
        logits: Unnormalized logit predictions of shape ``(B, H, W, C)``.
        targets: Target masks in ``[0, 1]`` of shape ``(B, H, W, C)``.
        pool_size: Odd spatial kernel size for local average pooling (default ``31``).

    Returns:
        Scalar float32 structure loss.
    """
    if pool_size <= 0 or pool_size % 2 == 0:
        msg = f"pool_size must be a positive odd integer, got {pool_size}."
        raise ValueError(msg)

    logits_f32 = logits.astype(jnp.float32)
    targets_f32 = targets.astype(jnp.float32)

    pad = pool_size // 2
    window_sum = jax.lax.reduce_window(
        targets_f32,
        init_value=jnp.array(0.0, dtype=jnp.float32),
        computation=jax.lax.add,
        window_dimensions=(1, pool_size, pool_size, 1),
        window_strides=(1, 1, 1, 1),
        padding=((0, 0), (pad, pad), (pad, pad), (0, 0)),
    )
    avg_target = window_sum / float(pool_size * pool_size)
    weit = 1.0 + 5.0 * jnp.abs(avg_target - targets_f32)

    bce_map = optax.sigmoid_binary_cross_entropy(logits_f32, targets_f32)
    wbce = jnp.sum(weit * bce_map, axis=(1, 2)) / jnp.sum(weit, axis=(1, 2))

    probs = jax.nn.sigmoid(logits_f32)
    inter = jnp.sum((probs * targets_f32) * weit, axis=(1, 2))
    union = jnp.sum((probs + targets_f32) * weit, axis=(1, 2))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return jnp.mean(wbce + wiou)
