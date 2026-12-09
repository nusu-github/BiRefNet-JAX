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


def _resize_2d_align_corners(x: jax.Array, h_out: int, w_out: int) -> jax.Array:
    """Fused single-pass 2D NHWC bilinear resize with ``align_corners=True``.

    Avoids materializing intermediate ``(B, H_out, W_in, C)`` buffers by computing
    flat 2D spatial indices directly and blending four corners via three FMA lerps.
    """
    b, h_in, w_in, c = x.shape
    cy = jnp.linspace(0.0, float(h_in - 1), h_out, dtype=jnp.float32)
    cx = jnp.linspace(0.0, float(w_in - 1), w_out, dtype=jnp.float32)
    y0 = jnp.floor(cy).astype(jnp.int32)
    x0 = jnp.floor(cx).astype(jnp.int32)
    y1 = jnp.minimum(y0 + 1, h_in - 1)
    x1 = jnp.minimum(x0 + 1, w_in - 1)

    ay = (cy - y0.astype(jnp.float32)).astype(x.dtype)[None, :, None, None]
    ax = (cx - x0.astype(jnp.float32)).astype(x.dtype)[None, None, :, None]

    x_flat = x.reshape(b, h_in * w_in, c)
    r0 = y0[:, None] * w_in
    r1 = y1[:, None] * w_in
    idx00 = (r0 + x0[None, :]).reshape(-1)
    idx01 = (r0 + x1[None, :]).reshape(-1)
    idx10 = (r1 + x0[None, :]).reshape(-1)
    idx11 = (r1 + x1[None, :]).reshape(-1)

    v00 = x_flat[:, idx00, :].reshape(b, h_out, w_out, c)
    v01 = x_flat[:, idx01, :].reshape(b, h_out, w_out, c)
    v10 = x_flat[:, idx10, :].reshape(b, h_out, w_out, c)
    v11 = x_flat[:, idx11, :].reshape(b, h_out, w_out, c)

    top = v00 + (v01 - v00) * ax
    bot = v10 + (v11 - v10) * ax
    return top + (bot - top) * ay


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

    # Degenerate 1-pixel or single-axis resize uses minimal 1D passes (2 gathers instead of 4).
    if h_in == h_out or w_in == w_out or h_in == 1 or w_in == 1 or h_out == 1 or w_out == 1:
        if h_out * w_in <= h_in * w_out:
            y = _resize_axis_align_corners(x, axis=1, out_size=h_out)
            return _resize_axis_align_corners(y, axis=2, out_size=w_out)
        y = _resize_axis_align_corners(x, axis=2, out_size=w_out)
        return _resize_axis_align_corners(y, axis=1, out_size=h_out)

    return _resize_2d_align_corners(x, h_out, w_out)
