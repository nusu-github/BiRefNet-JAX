"""Memory-efficient pure-JAX modulated Deformable Convolution v2 (NHWC).

Matches ``torchvision.ops.deform_conv2d`` with exact ``(dy, dx)`` offset
ordering, ``2 * sigmoid(modulator)`` scaling, and zero-padded bilinear sampling.
Uses a fused offset+modulator convolution, branchless 1-pixel zero-padded
bilinear interpolation, and bounded-memory spatial tiling into full-kernel GEMMs
with per-tile activation checkpointing so large kernels (e.g. ``7x7`` at
``256x256``) run at high Tensor Core utilization without OOMing.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import qwix
from flax import nnx

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)
_ORIG_CONV_CODE = jax.lax.conv_general_dilated.__code__
_ORIG_DOT_CODE = jax.lax.dot_general.__code__


def is_plain_conv(conv: nnx.Conv) -> bool:
    """Return True when ``conv`` holds plain JAX array weights with no op interceptor active."""
    return (
        type(conv) is nnx.Conv
        and jax.lax.conv_general_dilated.__code__ is _ORIG_CONV_CODE
        and jax.lax.dot_general.__code__ is _ORIG_DOT_CODE
        and isinstance(conv.kernel[...], jax.Array)
        and (conv.bias is None or isinstance(conv.bias[...], jax.Array))
    )


def can_fuse_conv_weights(conv: nnx.Conv) -> bool:
    """Return True when ``conv`` can safely fuse raw or boxed ``QArray`` weights directly.

    Returns ``False`` during Qwix's initial ``64x64`` parameter-discovery trace and under dynamic
    fake-quantization (``QtProvider`` / QAT) or strict native-integer execution so those modes run
    standard ``nnx.Conv.__call__`` hooks, and ``True`` for plain float execution and post-init
    compressed-``QArray`` inference.
    """
    if is_plain_conv(conv):
        return True
    return (
        type(conv) is nnx.Conv
        and bool(getattr(conv, "_birefnet_boxed_fusion", False))
        and (conv.bias is None or isinstance(conv.bias[...], jax.Array))
    )


# Cap each spatial tile's gathered ``(B, tile_h, W_out, K, C_in)`` buffer to ~48 MiB so
# 7x7 at 512x512 (2048x2048 input) uses 32-row tiles in FP16 / 16-row tiles in FP32,
# keeping all four bilinear corner gathers well within 6 GB VRAM while saturating
# K*C_in Tensor Core GEMMs (J-DOCUMENTED-MAGIC).
_MAX_TILE_BYTES: int = 48 * 1024 * 1024


def _unwrap_kernel_array(raw_kernel: Any) -> jax.Array:
    """Return a floating-point ``jax.Array`` kernel, dequantizing Qwix ``WithAux``/``QArray``."""
    if hasattr(raw_kernel, "array"):
        raw_kernel = raw_kernel.array
    if isinstance(raw_kernel, qwix.QArray):
        return qwix.dequantize(raw_kernel)
    return raw_kernel


def unwrap_conv_kernel(conv: nnx.Conv) -> jax.Array:
    """Return ``conv``'s floating-point kernel array, dequantizing ``WithAux``/``QArray``."""
    return _unwrap_kernel_array(conv.kernel[...])


def _to_pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    return (value[0], value[1])


def prepare_deform_padded_input(x: jax.Array) -> tuple[jax.Array, int, int]:
    """Zero-pad an NHWC tensor by 1 pixel on all spatial sides and flatten ``(B, H+2, W+2)``.

    Out-of-bounds bilinear corners clipped to ``[0, H+1] x [0, W+1]`` land directly on the
    zero border, eliminating per-corner validity masks while matching exact zero-padded
    ``torchvision.ops.deform_conv2d`` semantics.

    Returns:
        Tuple ``(x_pad_flat, h_pad, w_pad)`` where ``x_pad_flat`` has shape
        ``(B * (H + 2) * (W + 2), C)``.
    """
    b, h_in, w_in, c_in = x.shape
    hp = h_in + 2
    wp = w_in + 2
    x_pad = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    return x_pad.reshape(b * hp * wp, c_in), hp, wp


def _select_tile_h(
    b: int,
    h_out: int,
    w_out: int,
    num_taps: int,
    c_in: int,
    itemsize: int,
) -> int:
    """Choose a spatial row tile height keeping the gathered buffer under ``_MAX_TILE_BYTES``.

    Prefers the largest exact divisor of ``h_out`` within the memory budget so every spatial tile
    has identical Tensor Core-friendly dimensions (e.g. four ``64x256`` tiles for ``256x256``
    instead of unequal ``83/83/83/7`` chunks).
    """
    bytes_per_row = max(1, b * w_out * num_taps * c_in * itemsize)
    if bytes_per_row * h_out <= _MAX_TILE_BYTES:
        return h_out
    max_rows = max(1, min(h_out, _MAX_TILE_BYTES // bytes_per_row))
    for cand in range(max_rows, 0, -1):
        if h_out % cand == 0:
            return cand
    return max_rows


class DeformableConv2d(nnx.Module):
    """Modulated 2D deformable convolution (DCNv2) in NHWC layout.

    Submodules mirror upstream BiRefNet's ``DeformableConv2d``:
    - ``offset_conv``: predicts ``2 * kH * kW`` interleaved ``(dy, dx)`` offsets (zero-init).
    - ``modulator_conv``: predicts ``kH * kW`` mask logits scaled by ``2 * sigmoid`` (zero-init).
    - ``regular_conv``: holds the convolution kernel ``(kH, kW, C_in, C_out)`` and optional bias.

    At initialization, offsets are identically ``0`` and modulators are identically ``1``,
    producing output mathematically equivalent to a standard ``Conv2d``.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Number of output feature channels.
        kernel_size: Convolution kernel height and width.
        stride: Convolution stride along ``(H, W)``.
        padding: Symmetric zero padding along ``(H, W)``.
        dilation: Kernel dilation along ``(H, W)``.
        use_bias: Whether ``regular_conv`` includes a learnable bias term.
        dtype: Compute dtype for activations and dot products.
        rngs: NNX RNG collection for parameter initialization.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 1,
        dilation: int | tuple[int, int] = 1,
        *,
        use_bias: bool = False,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _to_pair(kernel_size)
        self.stride = _to_pair(stride)
        self.padding = _to_pair(padding)
        self.dilation = _to_pair(dilation)
        self.dtype = dtype

        kh, kw = self.kernel_size
        ph, pw = self.padding
        num_taps = kh * kw
        pad_spec = ((ph, ph), (pw, pw))

        self.offset_conv = nnx.Conv(
            in_features=in_channels,
            out_features=2 * num_taps,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=pad_spec,
            kernel_dilation=self.dilation,
            use_bias=True,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            dtype=dtype,
            rngs=rngs,
        )
        self.modulator_conv = nnx.Conv(
            in_features=in_channels,
            out_features=num_taps,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=pad_spec,
            kernel_dilation=self.dilation,
            use_bias=True,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            dtype=dtype,
            rngs=rngs,
        )
        self.regular_conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=pad_spec,
            kernel_dilation=self.dilation,
            use_bias=use_bias,
            dtype=dtype,
            rngs=rngs,
        )

    def _compute_offset_modulator(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Compute ``(offset, modulator)``, fusing both convs when unquantized."""
        kh, kw = self.kernel_size
        ph, pw = self.padding
        num_taps = kh * kw

        # Only fuse raw kernels when both submodules hold plain unquantized JAX arrays and no op
        # interceptor (e.g. Qwix) is active, so quantized modules execute through __call__ hooks.
        if (
            can_fuse_conv_weights(self.offset_conv)
            and can_fuse_conv_weights(self.modulator_conv)
            and self.offset_conv.bias is not None
            and self.modulator_conv.bias is not None
        ):
            w_om = jnp.concatenate(
                [
                    unwrap_conv_kernel(self.offset_conv).astype(x.dtype),
                    unwrap_conv_kernel(self.modulator_conv).astype(x.dtype),
                ],
                axis=-1,
            )
            b_om = jnp.concatenate(
                [self.offset_conv.bias[...], self.modulator_conv.bias[...]],
                axis=-1,
            ).astype(x.dtype)
            om = (
                jax.lax.conv_general_dilated(
                    x,
                    w_om,
                    window_strides=self.stride,
                    padding=((ph, ph), (pw, pw)),
                    rhs_dilation=self.dilation,
                    dimension_numbers=("NHWC", "HWIO", "NHWC"),
                )
                + b_om
            )
            offset = om[..., : 2 * num_taps]
            modulator = jnp.asarray(2.0, dtype=x.dtype) * jax.nn.sigmoid(om[..., 2 * num_taps :])
            return offset, modulator

        offset = self.offset_conv(x)
        modulator = jnp.asarray(2.0, dtype=x.dtype) * jax.nn.sigmoid(self.modulator_conv(x))
        return offset, modulator

    def forward_fused(
        self,
        x: jax.Array,
        *,
        padded_input: tuple[jax.Array, int, int] | None = None,
        offset_modulator: tuple[jax.Array, jax.Array] | None = None,
        bn_scale: jax.Array | None = None,
        bn_bias: jax.Array | None = None,
        apply_relu: bool = False,
        out_proj_kernel: jax.Array | None = None,
        train: bool = False,
    ) -> jax.Array:
        """Execute modulated deformable conv with optional shared padding and fused epilogue.

        All optional fusions are algebraically exact:
        - ``padded_input`` reuses a 1-pixel zero-padded flattened input across parallel branches.
        - ``offset_modulator`` supplies precomputed ``(offset, modulator)`` tensors.
        - ``bn_scale`` / ``bn_bias`` fold eval-mode BatchNorm directly into the GEMM weight/bias.
        - ``apply_relu`` + ``out_proj_kernel`` fuse per-tile ReLU and a trailing ``1x1`` channel
          projection inside each spatial tile so full-width ``(B, H, W, C_out)`` buffers never
          materialize in HBM.
        """
        x = x.astype(self.dtype)
        b, h_in, w_in, c_in = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        dh, dw = self.dilation
        num_taps = kh * kw

        if offset_modulator is not None:
            offset, modulator = offset_modulator
        else:
            offset, modulator = self._compute_offset_modulator(x)
        _, h_out, w_out, _ = offset.shape

        if padded_input is not None:
            x_flat, hp, wp = padded_input
        else:
            x_flat, hp, wp = prepare_deform_padded_input(x)

        # Fold optional eval-mode BatchNorm affine scale & bias into regular_conv kernel & bias.
        kernel = _unwrap_kernel_array(self.regular_conv.kernel[...]).astype(jnp.float32)
        bias: jax.Array | None = (
            self.regular_conv.bias[...].astype(jnp.float32)
            if self.regular_conv.bias is not None
            else None
        )
        if bn_scale is not None:
            scale_f32 = bn_scale.astype(jnp.float32)
            kernel = kernel * scale_f32[None, None, None, :]
            if bias is not None:
                bias = bias * scale_f32
        if bn_bias is not None:
            bias_f32 = bn_bias.astype(jnp.float32)
            bias = bias_f32 if bias is None else bias + bias_f32

        kernel_2d = kernel.astype(x.dtype).reshape(num_taps * c_in, self.out_channels)
        bias_typed = bias.astype(x.dtype) if bias is not None else None
        proj_2d = out_proj_kernel.astype(x.dtype) if out_proj_kernel is not None else None
        final_out_ch = proj_2d.shape[1] if proj_2d is not None else self.out_channels

        ky_offs = jnp.repeat(jnp.arange(kh, dtype=jnp.float32) * float(dh), kw)[None, None, None, :]
        kx_offs = jnp.tile(jnp.arange(kw, dtype=jnp.float32) * float(dw), kh)[None, None, None, :]
        base_x = (jnp.arange(w_out, dtype=jnp.float32) * float(sw) - float(pw))[None, None, :, None]
        b_base = (jnp.arange(b, dtype=jnp.int32) * (hp * wp))[:, None, None, None]

        def _run_tile_body(
            off_y_t: jax.Array,
            off_x_t: jax.Array,
            mod_t: jax.Array,
            base_y_t: jax.Array,
        ) -> jax.Array:
            # Unshifted coordinates in [-1, H_in] x [-1, W_in] for exact torchvision boundary check.
            y_coord = base_y_t + ky_offs + off_y_t.astype(jnp.float32)
            x_coord = base_x + kx_offs + off_x_t.astype(jnp.float32)

            # Mask scalar modulator strictly outside (-1, H_in) x (-1, W_in) so both value and
            # coordinate gradients at exact boundary integers (e.g. y_coord == -1.0) are zero.
            in_bounds = (
                (y_coord > -1.0)
                & (y_coord < float(h_in))
                & (x_coord > -1.0)
                & (x_coord < float(w_in))
            )
            mod_eff = jnp.where(in_bounds, mod_t, jnp.asarray(0.0, dtype=x.dtype))[..., None]

            # Shift by +1 into the 1-pixel zero-padded input lattice.
            y_pad = y_coord + 1.0
            x_pad = x_coord + 1.0
            y0_f = jnp.floor(y_pad)
            x0_f = jnp.floor(x_pad)
            ly = (y_pad - y0_f).astype(x.dtype)[..., None]
            lx = (x_pad - x0_f).astype(x.dtype)[..., None]

            y0_raw = y0_f.astype(jnp.int32)
            x0_raw = x0_f.astype(jnp.int32)
            y0_i = jnp.clip(y0_raw, 0, hp - 1)
            y1_i = jnp.clip(y0_raw + 1, 0, hp - 1)
            x0_i = jnp.clip(x0_raw, 0, wp - 1)
            x1_i = jnp.clip(x0_raw + 1, 0, wp - 1)

            r0 = b_base + y0_i * wp
            r1 = b_base + y1_i * wp
            v00 = x_flat[r0 + x0_i]
            v01 = x_flat[r0 + x1_i]
            v10 = x_flat[r1 + x0_i]
            v11 = x_flat[r1 + x1_i]

            top = v00 + (v01 - v00) * lx
            bot = v10 + (v11 - v10) * lx
            sampled = (top + (bot - top) * ly) * mod_eff

            th = off_y_t.shape[1]
            sampled_2d = sampled.reshape(b * th * w_out, num_taps * c_in)
            y_tile = jnp.dot(sampled_2d, kernel_2d)
            if bias_typed is not None:
                y_tile = y_tile + bias_typed[None, :]
            if apply_relu:
                y_tile = nnx.relu(y_tile)
            if proj_2d is not None:
                y_tile = jnp.dot(y_tile, proj_2d)
            return y_tile.reshape(b, th, w_out, final_out_ch)

        # In FP16 training with large kernels (e.g. 7x7 = 49 taps), gathering all taps at once
        # creates heavy 49-way FP16 atomicAdd scatter contention on backward; chunking by kernel
        # row (kh=7 chunks of kw=7 taps) eliminates scatter contention while keeping GEMMs fast.
        if train and num_taps > 9 and kh > 1 and x.dtype == jnp.float16:
            kernel_rows = kernel.astype(x.dtype).reshape(kh, kw * c_in, self.out_channels)
            base_y_full = (jnp.arange(h_out, dtype=jnp.float32) * float(sh) - float(ph))[
                None, :, None, None
            ]
            off_y_rows = offset[..., 0::2].reshape(b, h_out, w_out, kh, kw).transpose(3, 0, 1, 2, 4)
            off_x_rows = offset[..., 1::2].reshape(b, h_out, w_out, kh, kw).transpose(3, 0, 1, 2, 4)
            mod_rows = modulator.reshape(b, h_out, w_out, kh, kw).transpose(3, 0, 1, 2, 4)
            ky_row_offs = jnp.arange(kh, dtype=jnp.float32) * float(dh)
            kx_row_offs = (jnp.arange(kw, dtype=jnp.float32) * float(dw))[None, None, None, :]

            @jax.checkpoint
            def _scan_kernel_row(
                acc: jax.Array,
                row_data: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, None]:
                dy_r, dx_r, mod_r, w_r, ky_off = row_data
                y_coord = base_y_full + ky_off + dy_r.astype(jnp.float32)
                x_coord = base_x + kx_row_offs + dx_r.astype(jnp.float32)
                in_bounds = (
                    (y_coord > -1.0)
                    & (y_coord < float(h_in))
                    & (x_coord > -1.0)
                    & (x_coord < float(w_in))
                )
                mod_eff = jnp.where(in_bounds, mod_r, jnp.asarray(0.0, dtype=x.dtype))[..., None]
                y_pad = y_coord + 1.0
                x_pad = x_coord + 1.0
                y0_f = jnp.floor(y_pad)
                x0_f = jnp.floor(x_pad)
                ly = (y_pad - y0_f).astype(x.dtype)[..., None]
                lx = (x_pad - x0_f).astype(x.dtype)[..., None]
                y0_raw = y0_f.astype(jnp.int32)
                x0_raw = x0_f.astype(jnp.int32)
                y0_i = jnp.clip(y0_raw, 0, hp - 1)
                y1_i = jnp.clip(y0_raw + 1, 0, hp - 1)
                x0_i = jnp.clip(x0_raw, 0, wp - 1)
                x1_i = jnp.clip(x0_raw + 1, 0, wp - 1)
                r0 = b_base + y0_i * wp
                r1 = b_base + y1_i * wp
                v00 = x_flat[r0 + x0_i]
                v01 = x_flat[r0 + x1_i]
                v10 = x_flat[r1 + x0_i]
                v11 = x_flat[r1 + x1_i]
                top = v00 + (v01 - v00) * lx
                bot = v10 + (v11 - v10) * lx
                sampled = (top + (bot - top) * ly) * mod_eff
                y_row = jnp.dot(sampled.reshape(b * h_out * w_out, kw * c_in), w_r)
                return acc + y_row.reshape(b, h_out, w_out, self.out_channels), None

            init_acc = jnp.zeros((b, h_out, w_out, self.out_channels), dtype=x.dtype)
            out, _ = jax.lax.scan(
                _scan_kernel_row,
                init_acc,
                (off_y_rows, off_x_rows, mod_rows, kernel_rows, ky_row_offs),
            )
            if bias_typed is not None:
                out = out + bias_typed[None, None, None, :]
            if apply_relu:
                out = nnx.relu(out)
            if proj_2d is not None:
                out = jnp.dot(out, proj_2d)
            return out

        tile_h = _select_tile_h(b, h_out, w_out, num_taps, c_in, jnp.dtype(x.dtype).itemsize)
        if tile_h >= h_out:
            base_y = (jnp.arange(h_out, dtype=jnp.float32) * float(sh) - float(ph))[
                None, :, None, None
            ]
            return _run_tile_body(offset[..., 0::2], offset[..., 1::2], modulator, base_y)

        _run_tile = jax.checkpoint(_run_tile_body)
        if (h_out % tile_h) == 0:
            # Prefer jax.lax.map over unrolled Python slices for evenly divisible tiles so XLA
            # never merges all tiles into a single multi-output tuple fusion (saves 4x peak
            # activation memory and avoids register spilling).
            num_tiles = h_out // tile_h
            local_y = (jnp.arange(tile_h, dtype=jnp.float32) * float(sh))[None, :, None, None]
            oy = (
                offset[..., 0::2]
                .reshape(b, num_tiles, tile_h, w_out, num_taps)
                .transpose(1, 0, 2, 3, 4)
            )
            ox = (
                offset[..., 1::2]
                .reshape(b, num_tiles, tile_h, w_out, num_taps)
                .transpose(1, 0, 2, 3, 4)
            )
            md = modulator.reshape(b, num_tiles, tile_h, w_out, num_taps).transpose(1, 0, 2, 3, 4)
            y_starts = jnp.arange(num_tiles, dtype=jnp.float32) * float(tile_h * sh) - float(ph)
            outs = jax.lax.map(
                lambda td: _run_tile(td[0], td[1], td[2], td[3] + local_y),
                (oy, ox, md, y_starts),
            )
            return jnp.transpose(outs, (1, 0, 2, 3, 4)).reshape(b, h_out, w_out, final_out_ch)

        chunks: list[jax.Array] = []
        for start in range(0, h_out, tile_h):
            end = min(h_out, start + tile_h)
            by = (jnp.arange(start, end, dtype=jnp.float32) * float(sh) - float(ph))[
                None, :, None, None
            ]
            chunks.append(
                _run_tile(
                    offset[:, start:end, :, 0::2],
                    offset[:, start:end, :, 1::2],
                    modulator[:, start:end, :, :],
                    by,
                )
            )
        return jnp.concatenate(chunks, axis=1)

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply modulated deformable convolution to NHWC input ``(B, H, W, C_in)``.

        Args:
            x: Input feature tensor of shape ``(B, H_in, W_in, C_in)``.

        Returns:
            Output feature tensor of shape ``(B, H_out, W_out, C_out)``.
        """
        return self.forward_fused(x)
