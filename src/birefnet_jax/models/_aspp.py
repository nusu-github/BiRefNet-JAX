"""Atrous Spatial Pyramid Pooling (ASPP and ASPPDeformable) modules in Flax NNX."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from birefnet_jax.models._deform_conv import DeformableConv2d
from birefnet_jax.models._interpolate import bilinear_resize

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)


class _GlobalAvgPoolBlock(nnx.Module):
    """Global average pooling followed by 1x1 conv, optional BatchNorm, and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        use_bn: bool = True,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="VALID",
            use_bias=False,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn: nnx.BatchNorm | None = (
            nnx.BatchNorm(
                num_features=out_channels,
                momentum=0.9,
                epsilon=1e-5,
                use_fast_variance=False,
                dtype=dtype,
                rngs=rngs,
            )
            if use_bn
            else None
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x = jnp.mean(x, axis=(1, 2), keepdims=True)
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x, use_running_average=not train)
        return nnx.relu(x)


class _ASPPModule(nnx.Module):
    """Single dilated convolution branch for :class:`ASPP`."""

    def __init__(
        self,
        in_channels: int,
        planes: int,
        kernel_size: int,
        padding: int,
        dilation: int,
        *,
        use_bn: bool = True,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.atrous_conv = nnx.Conv(
            in_features=in_channels,
            out_features=planes,
            kernel_size=(kernel_size, kernel_size),
            strides=(1, 1),
            padding=((padding, padding), (padding, padding)),
            kernel_dilation=(dilation, dilation),
            use_bias=False,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn: nnx.BatchNorm | None = (
            nnx.BatchNorm(
                num_features=planes,
                momentum=0.9,
                epsilon=1e-5,
                use_fast_variance=False,
                dtype=dtype,
                rngs=rngs,
            )
            if use_bn
            else None
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x = self.atrous_conv(x)
        if self.bn is not None:
            x = self.bn(x, use_running_average=not train)
        return nnx.relu(x)


class ASPP(nnx.Module):
    """Standard Atrous Spatial Pyramid Pooling module (NHWC).

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count; defaults to ``in_channels``.
        output_stride: Effective encoder stride (``16`` or ``8``).
        inter_channels: Branch channel width (upstream default ``256``).
        use_bn: Whether to include BatchNorm layers.
        dtype: Compute dtype.
        rngs: NNX RNG collection.
    """

    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int | None = None,
        *,
        output_stride: int = 16,
        inter_channels: int = 256,
        use_bn: bool = True,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        out_ch = in_channels if out_channels is None else out_channels
        if output_stride == 16:
            dilations = (1, 6, 12, 18)
        elif output_stride == 8:
            dilations = (1, 12, 24, 36)
        else:
            msg = f"Unsupported output_stride={output_stride}; expected 16 or 8."
            raise ValueError(msg)

        self.aspp1 = _ASPPModule(
            in_channels,
            inter_channels,
            1,
            padding=0,
            dilation=dilations[0],
            use_bn=use_bn,
            dtype=dtype,
            rngs=rngs,
        )
        self.aspp2 = _ASPPModule(
            in_channels,
            inter_channels,
            3,
            padding=dilations[1],
            dilation=dilations[1],
            use_bn=use_bn,
            dtype=dtype,
            rngs=rngs,
        )
        self.aspp3 = _ASPPModule(
            in_channels,
            inter_channels,
            3,
            padding=dilations[2],
            dilation=dilations[2],
            use_bn=use_bn,
            dtype=dtype,
            rngs=rngs,
        )
        self.aspp4 = _ASPPModule(
            in_channels,
            inter_channels,
            3,
            padding=dilations[3],
            dilation=dilations[3],
            use_bn=use_bn,
            dtype=dtype,
            rngs=rngs,
        )
        self.global_avg_pool = _GlobalAvgPoolBlock(
            in_channels, inter_channels, use_bn=use_bn, dtype=dtype, rngs=rngs
        )
        self.conv1 = nnx.Conv(
            in_features=inter_channels * 5,
            out_features=out_ch,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="VALID",
            use_bias=False,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn1: nnx.BatchNorm | None = (
            nnx.BatchNorm(
                num_features=out_ch,
                momentum=0.9,
                epsilon=1e-5,
                use_fast_variance=False,
                dtype=dtype,
                rngs=rngs,
            )
            if use_bn
            else None
        )
        self.dropout = nnx.Dropout(rate=0.5, rngs=rngs)

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x1 = self.aspp1(x, train=train)
        x2 = self.aspp2(x, train=train)
        x3 = self.aspp3(x, train=train)
        x4 = self.aspp4(x, train=train)
        x5 = self.global_avg_pool(x, train=train)
        x5 = bilinear_resize(x5, (x1.shape[1], x1.shape[2]), align_corners=True)
        out = jnp.concatenate([x1, x2, x3, x4, x5], axis=-1)
        out = self.conv1(out)
        if self.bn1 is not None:
            out = self.bn1(out, use_running_average=not train)
        out = nnx.relu(out)
        return self.dropout(out, deterministic=not train)


class _ASPPModuleDeformable(nnx.Module):
    """Single deformable convolution branch for :class:`ASPPDeformable`."""

    def __init__(
        self,
        in_channels: int,
        planes: int,
        kernel_size: int,
        padding: int,
        *,
        use_bn: bool = True,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.atrous_conv = DeformableConv2d(
            in_channels=in_channels,
            out_channels=planes,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            use_bias=False,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn: nnx.BatchNorm | None = (
            nnx.BatchNorm(
                num_features=planes,
                momentum=0.9,
                epsilon=1e-5,
                use_fast_variance=False,
                dtype=dtype,
                rngs=rngs,
            )
            if use_bn
            else None
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x = self.atrous_conv(x)
        if self.bn is not None:
            x = self.bn(x, use_running_average=not train)
        return nnx.relu(x)


class ASPPDeformable(nnx.Module):
    """Deformable ASPP module used in BiRefNet decoder and squeeze blocks (NHWC).

    Combines a ``1x1`` deformable branch, ``len(parallel_block_sizes)`` parallel
    deformable branches (default kernels ``1, 3, 7``), and a global average pooling
    branch before ``1x1`` projection, BatchNorm, ReLU, and dropout ``0.5``.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count; defaults to ``in_channels``.
        parallel_block_sizes: Kernel sizes for the parallel deformable branches.
        inter_channels: Branch channel width (upstream default ``256``).
        use_bn: Whether to include BatchNorm layers.
        dtype: Compute dtype.
        rngs: NNX RNG collection.
    """

    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int | None = None,
        *,
        parallel_block_sizes: tuple[int, ...] = (1, 3, 7),
        inter_channels: int = 256,
        use_bn: bool = True,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        out_ch = in_channels if out_channels is None else out_channels

        self.aspp1 = _ASPPModuleDeformable(
            in_channels,
            inter_channels,
            kernel_size=1,
            padding=0,
            use_bn=use_bn,
            dtype=dtype,
            rngs=rngs,
        )
        self.aspp_deforms = nnx.List(
            [
                _ASPPModuleDeformable(
                    in_channels,
                    inter_channels,
                    kernel_size=conv_size,
                    padding=conv_size // 2,
                    use_bn=use_bn,
                    dtype=dtype,
                    rngs=rngs,
                )
                for conv_size in parallel_block_sizes
            ]
        )
        self.global_avg_pool = _GlobalAvgPoolBlock(
            in_channels, inter_channels, use_bn=use_bn, dtype=dtype, rngs=rngs
        )
        self.conv1 = nnx.Conv(
            in_features=inter_channels * (2 + len(parallel_block_sizes)),
            out_features=out_ch,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="VALID",
            use_bias=False,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn1: nnx.BatchNorm | None = (
            nnx.BatchNorm(
                num_features=out_ch,
                momentum=0.9,
                epsilon=1e-5,
                use_fast_variance=False,
                dtype=dtype,
                rngs=rngs,
            )
            if use_bn
            else None
        )
        self.dropout = nnx.Dropout(rate=0.5, rngs=rngs)

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x1 = self.aspp1(x, train=train)
        x_deforms = [branch(x, train=train) for branch in self.aspp_deforms]
        x5 = self.global_avg_pool(x, train=train)
        x5 = bilinear_resize(x5, (x1.shape[1], x1.shape[2]), align_corners=True)
        out = jnp.concatenate([x1, *x_deforms, x5], axis=-1)
        out = self.conv1(out)
        if self.bn1 is not None:
            out = self.bn1(out, use_running_average=not train)
        out = nnx.relu(out)
        return self.dropout(out, deterministic=not train)
