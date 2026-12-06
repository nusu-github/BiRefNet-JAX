"""Exact NHWC bilinear spatial resizing matching PyTorch ``align_corners`` semantics."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _resize_axis_align_corners(x: jax.Array, axis: int, out_size: int) -> jax.Array:
    """Resize a 4D NHWC tensor along axis ``1`` (H) or ``2`` (W) with ``align_corners=True``."""
    in_size = x.shape[axis]
    if in_size == out_size:
        return x
    if in_size == 1:
        return jnp.repeat(x, out_size, axis=axis)
    if out_size == 1:
        return x[:, :1, :, :] if axis == 1 else x[:, :, :1, :]

    coords = jnp.linspace(0.0, float(in_size - 1), out_size, dtype=jnp.float32)
    idx0 = jnp.floor(coords).astype(jnp.int32)
    idx1 = jnp.minimum(idx0 + 1, in_size - 1)
    alpha = (coords - idx0.astype(jnp.float32)).astype(x.dtype)
    w0 = jnp.asarray(1.0, dtype=x.dtype) - alpha

    if axis == 1:
        return (
            x[:, idx0, :, :] * w0[None, :, None, None]
            + x[:, idx1, :, :] * alpha[None, :, None, None]
        )
    return (
        x[:, :, idx0, :] * w0[None, None, :, None] + x[:, :, idx1, :] * alpha[None, None, :, None]
    )


def bilinear_resize(
    x: jax.Array,
    target_hw: tuple[int, int],
    *,
    align_corners: bool = True,
) -> jax.Array:
    """Resize an NHWC tensor ``(B, H, W, C)`` with exact bilinear interpolation.

    When ``align_corners=True``, corner pixels of input and output align exactly
    using ``linspace(0, N_in - 1, N_out)`` (matching PyTorch
    ``F.interpolate(..., mode='bilinear', align_corners=True)``). When
    ``align_corners=False``, delegates to ``jax.image.resize(..., method='bilinear')``.

    Args:
        x: Input 4D tensor in NHWC layout ``(B, H_in, W_in, C)``.
        target_hw: Target spatial dimensions ``(H_out, W_out)``.
        align_corners: Whether to align corner pixel centers. Defaults to ``True``.

    Returns:
        Resized tensor of shape ``(B, H_out, W_out, C)`` with the same dtype as ``x``.

    Raises:
        ValueError: If ``x`` is not 4D or ``target_hw`` contains non-positive dimensions.
    """
    if x.ndim != 4:
        msg = f"Expected 4D NHWC tensor, got shape {x.shape}."
        raise ValueError(msg)
    h_out, w_out = target_hw[0], target_hw[1]
    if h_out <= 0 or w_out <= 0:
        msg = f"target_hw dimensions must be positive, got {target_hw}."
        raise ValueError(msg)

    b, h_in, w_in, c = x.shape
    if h_in == h_out and w_in == w_out:
        return x

    if not align_corners:
        return jax.image.resize(
            x,
            shape=(b, h_out, w_out, c),
            method="bilinear",
            antialias=False,
        ).astype(x.dtype)

    # Order the two 1D passes to minimize intermediate activation footprint.
    if h_out * w_in <= h_in * w_out:
        y = _resize_axis_align_corners(x, axis=1, out_size=h_out)
        return _resize_axis_align_corners(y, axis=2, out_size=w_out)
    y = _resize_axis_align_corners(x, axis=2, out_size=w_out)
    return _resize_axis_align_corners(y, axis=1, out_size=h_out)
