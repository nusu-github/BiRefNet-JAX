"""Memory-efficient pure-JAX modulated Deformable Convolution v2 (NHWC).

Matches ``torchvision.ops.deform_conv2d`` with exact ``(dy, dx)`` offset
ordering, ``2 * sigmoid(modulator)`` scaling, and zero-padded bilinear sampling.
Kernel taps are accumulated via ``jax.lax.scan`` with per-tap checkpointing so
large kernels (e.g. ``7x7`` at ``256x256``) never materialize a 5D intermediate.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)


def _to_pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    return (value[0], value[1])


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

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply modulated deformable convolution to NHWC input ``(B, H, W, C_in)``.

        Args:
            x: Input feature tensor of shape ``(B, H_in, W_in, C_in)``.

        Returns:
            Output feature tensor of shape ``(B, H_out, W_out, C_out)``.
        """
        x = x.astype(self.dtype)
        b, h_in, w_in, _ = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        dh, dw = self.dilation
        num_taps = kh * kw

        offset = self.offset_conv(x)  # (B, H_out, W_out, 2 * K)
        modulator = jnp.asarray(2.0, dtype=x.dtype) * jax.nn.sigmoid(
            self.modulator_conv(x)
        )  # (B, H_out, W_out, K)
        _, h_out, w_out, _ = offset.shape

        kernel = self.regular_conv.kernel[...].astype(x.dtype)  # (kH, kW, C_in, C_out)
        kernel_flat = kernel.reshape(num_taps, self.in_channels, self.out_channels)

        base_y = (jnp.arange(h_out, dtype=jnp.float32) * float(sh) - float(ph))[None, :, None]
        base_x = (jnp.arange(w_out, dtype=jnp.float32) * float(sw) - float(pw))[None, None, :]
        b_idx = jnp.arange(b, dtype=jnp.int32)[:, None, None]

        def _sample_and_project(
            y_coord: jax.Array,
            x_coord: jax.Array,
            mod_k: jax.Array,
            w_k: jax.Array,
        ) -> jax.Array:
            y0 = jnp.floor(y_coord).astype(jnp.int32)
            x0 = jnp.floor(x_coord).astype(jnp.int32)
            y1 = y0 + 1
            x1 = x0 + 1

            ly = y_coord - y0.astype(jnp.float32)
            lx = x_coord - x0.astype(jnp.float32)
            hy = 1.0 - ly
            hx = 1.0 - lx

            # Exact torchvision deform_conv2d zero-padded boundary semantics:
            # contributions vanish outside (-1, H_in) x (-1, W_in) and for any out-of-bounds corner.
            in_bounds = (
                (y_coord > -1.0)
                & (y_coord < float(h_in))
                & (x_coord > -1.0)
                & (x_coord < float(w_in))
            )
            y0_v = (y0 >= 0) & (y0 < h_in) & in_bounds
            y1_v = (y1 >= 0) & (y1 < h_in) & in_bounds
            x0_v = (x0 >= 0) & (x0 < w_in) & in_bounds
            x1_v = (x1 >= 0) & (x1 < w_in) & in_bounds

            w00 = jnp.where(y0_v & x0_v, hy * hx, 0.0).astype(x.dtype)
            w01 = jnp.where(y0_v & x1_v, hy * lx, 0.0).astype(x.dtype)
            w10 = jnp.where(y1_v & x0_v, ly * hx, 0.0).astype(x.dtype)
            w11 = jnp.where(y1_v & x1_v, ly * lx, 0.0).astype(x.dtype)

            y0_c = jnp.clip(y0, 0, h_in - 1)
            y1_c = jnp.clip(y1, 0, h_in - 1)
            x0_c = jnp.clip(x0, 0, w_in - 1)
            x1_c = jnp.clip(x1, 0, w_in - 1)

            sampled = (
                x[b_idx, y0_c, x0_c] * w00[..., None]
                + x[b_idx, y0_c, x1_c] * w01[..., None]
                + x[b_idx, y1_c, x0_c] * w10[..., None]
                + x[b_idx, y1_c, x1_c] * w11[..., None]
            )
            sampled = sampled * mod_k[..., None]
            return jnp.einsum("bhwi,io->bhwo", sampled, w_k)

        if num_taps == 1:
            y_coord = base_y + offset[..., 0].astype(jnp.float32)
            x_coord = base_x + offset[..., 1].astype(jnp.float32)
            out = _sample_and_project(y_coord, x_coord, modulator[..., 0], kernel_flat[0])
        else:
            offset_y = jnp.transpose(offset[..., 0::2], (3, 0, 1, 2)).astype(jnp.float32)
            offset_x = jnp.transpose(offset[..., 1::2], (3, 0, 1, 2)).astype(jnp.float32)
            mod_all = jnp.transpose(modulator, (3, 0, 1, 2))
            ky_offs = jnp.repeat(jnp.arange(kh, dtype=jnp.float32) * float(dh), kw)
            kx_offs = jnp.tile(jnp.arange(kw, dtype=jnp.float32) * float(dw), kh)

            @jax.checkpoint
            def _scan_step(
                acc: jax.Array,
                tap: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, None]:
                dy, dx, mod_k, w_k, ky_off, kx_off = tap
                y_coord = base_y + ky_off + dy
                x_coord = base_x + kx_off + dx
                return acc + _sample_and_project(y_coord, x_coord, mod_k, w_k), None

            init_acc = jnp.zeros((b, h_out, w_out, self.out_channels), dtype=x.dtype)
            out, _ = jax.lax.scan(
                _scan_step,
                init_acc,
                (offset_y, offset_x, mod_all, kernel_flat, ky_offs, kx_offs),
            )

        if self.regular_conv.bias is not None:
            out = out + self.regular_conv.bias[...].astype(out.dtype)[None, None, None, :]
        return out
