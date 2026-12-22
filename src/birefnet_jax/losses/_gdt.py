"""Pure-JAX Kornia-compatible Laplacian edge operator and GDT gradient supervision loss."""

from collections.abc import Sequence

import jax
import jax.numpy as jnp

from birefnet_jax.losses._bce_iou import bce_with_logits_loss
from birefnet_jax.models._interpolate import bilinear_resize
from birefnet_jax.types import ImageNHWC, MaskNHWC, MultiScaleMaskNHWC


def laplacian_edge_map(
    x: ImageNHWC | MaskNHWC,
    *,
    kernel_size: int = 5,
    normalized: bool = True,
    reduce_channels: bool = True,
) -> jax.Array:
    """Compute a reflect-padded 2D Laplacian edge map in NHWC layout.

    Constructs the ``kernel_size x kernel_size`` discrete Laplacian stencil with ``+1`` off-center
    entries and ``1 - kernel_size**2`` at the center. When ``normalized=True``, divides by the
    L1 norm ``2 * (kernel_size**2 - 1)`` (e.g., ``+1/48`` off-center and ``-0.5`` at center for
    ``kernel_size=5``), matching ``kornia.filters.laplacian(x, kernel_size, border_type='reflect',
    normalized=True)``.

    Args:
        x: 4D NHWC tensor of shape ``(B, H, W, C)``.
        kernel_size: Odd integer kernel size ``>= 3`` (default ``5``).
        normalized: Whether to L1-normalize the Laplacian kernel (default ``True``).
        reduce_channels: When ``True`` and ``C > 1``, averages across channels first to produce a
            single-channel ``(B, H, W, 1)`` edge map (matching BiRefNet's grayscale input).

    Returns:
        Float32 Laplacian edge tensor of shape ``(B, H, W, 1)`` when ``reduce_channels=True`` or
        ``(B, H, W, C)`` otherwise.
    """
    if x.ndim != 4:
        msg = f"Expected 4D NHWC tensor, got shape {x.shape}."
        raise ValueError(msg)
    if kernel_size < 3 or kernel_size % 2 == 0:
        msg = f"kernel_size must be an odd integer >= 3, got {kernel_size}."
        raise ValueError(msg)

    x_f32 = x.astype(jnp.float32)
    if reduce_channels and x_f32.shape[-1] > 1:
        x_f32 = jnp.mean(x_f32, axis=-1, keepdims=True)

    channels = x_f32.shape[-1]
    kernel_2d = jnp.ones((kernel_size, kernel_size), dtype=jnp.float32)
    mid = kernel_size // 2
    kernel_2d = kernel_2d.at[mid, mid].set(1.0 - float(kernel_size * kernel_size))
    if normalized:
        kernel_2d = kernel_2d / jnp.sum(jnp.abs(kernel_2d))

    kernel_hwio = jnp.broadcast_to(
        kernel_2d[:, :, None, None],
        (kernel_size, kernel_size, 1, channels),
    )

    pad = kernel_size // 2
    x_padded = jnp.pad(
        x_f32,
        pad_width=((0, 0), (pad, pad), (pad, pad), (0, 0)),
        mode="reflect",
    )
    return jax.lax.conv_general_dilated(
        x_padded,
        kernel_hwio,
        window_strides=(1, 1),
        padding="VALID",
        feature_group_count=channels,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )


def gdt_loss(
    gdt_preds: Sequence[MultiScaleMaskNHWC],
    gdt_labels: Sequence[MultiScaleMaskNHWC],
    *,
    labels_are_logits: bool = True,
) -> jax.Array:
    """Gradient supervision (GDT) BCE loss summed across decoder scales.

    Each predicted gradient logit map is bilinearly resized (``align_corners=True``) to the
    spatial dimensions of its paired target map before computing numerically stable binary
    cross-entropy.

    Args:
        gdt_preds: Sequence of decoder gradient logit tensors of shape ``(B, H_k, W_k, 1)``.
        gdt_labels: Sequence of target gradient maps of shape ``(B, H, W, 1)`` paired with
            ``gdt_preds``.
        labels_are_logits: If ``True`` (matching BiRefNet's ``gdt_gt * upsample(m_k)`` targets),
            applies ``jax.nn.sigmoid`` to each target before BCE. If ``False``, clips targets to
            ``[0, 1]`` directly.

    Returns:
        Scalar float32 summed GDT loss across scales (``0.0`` if both sequences are empty).
    """
    if len(gdt_preds) != len(gdt_labels):
        msg = (
            f"gdt_preds and gdt_labels must have the same length, got "
            f"{len(gdt_preds)} and {len(gdt_labels)}."
        )
        raise ValueError(msg)

    total = jnp.array(0.0, dtype=jnp.float32)
    for pred, label in zip(gdt_preds, gdt_labels, strict=True):
        target_hw = (label.shape[1], label.shape[2])
        pred_resized = bilinear_resize(
            pred.astype(jnp.float32),
            target_hw,
            align_corners=True,
        )
        label_f32 = label.astype(jnp.float32)
        target_prob = (
            jax.nn.sigmoid(label_f32) if labels_are_logits else jnp.clip(label_f32, 0.0, 1.0)
        )
        total = total + bce_with_logits_loss(pred_resized, target_prob)
    return total
