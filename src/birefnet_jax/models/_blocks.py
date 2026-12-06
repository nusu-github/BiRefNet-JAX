"""BiRefNet decoder, lateral, and input-patch convolution blocks (Flax NNX)."""

from __future__ import annotations

from enum import StrEnum

import jax
import jax.numpy as jnp
from flax import nnx

from birefnet_jax.models._aspp import ASPP, ASPPDeformable

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)


class DecoderAttentionType(StrEnum):
    """Attention context module embedded inside decoder blocks."""

    NONE = ""
    ASPP = "ASPP"
    ASPP_DEFORMABLE = "ASPPDeformable"


class DecoderChannelsInter(StrEnum):
    """Rule for determining intermediate channels inside decoder blocks."""

    FIXED = "fixed"
    ADAPTIVE = "adap"


def _resolve_inter_channels(
    in_channels: int,
    inter_channels: int,
    mode: DecoderChannelsInter,
) -> int:
    if mode is DecoderChannelsInter.ADAPTIVE:
        return max(1, in_channels // 4)
    return inter_channels


class BasicDecBlk(nnx.Module):
    """Basic BiRefNet decoder block: Conv3x3 -> BN -> ReLU -> [ASPP/Deform] -> Conv3x3 -> BN.

    Args:
        in_channels: Input feature channels.
        out_channels: Output feature channels.
        inter_channels: Intermediate channel width when ``dec_channels_inter=FIXED``.
        dec_channels_inter: Whether intermediate channels are fixed (``64``)
            or adaptive (``in_channels // 4``).
        dec_att: Embedded multi-scale context module (``NONE``, ``ASPP``, or ``ASPP_DEFORMABLE``).
        use_bn: Whether to include BatchNorm layers.
        dtype: Compute dtype.
        rngs: NNX RNG collection.
    """

    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int = 64,
        *,
        inter_channels: int = 64,
        dec_channels_inter: DecoderChannelsInter = DecoderChannelsInter.FIXED,
        dec_att: DecoderAttentionType = DecoderAttentionType.ASPP_DEFORMABLE,
        use_bn: bool = True,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        mid_ch = _resolve_inter_channels(in_channels, inter_channels, dec_channels_inter)
        self.conv_in = nnx.Conv(
            in_features=in_channels,
            out_features=mid_ch,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn_in: nnx.BatchNorm | None = (
            nnx.BatchNorm(
                num_features=mid_ch,
                momentum=0.9,
                epsilon=1e-5,
                use_fast_variance=False,
                dtype=dtype,
                rngs=rngs,
            )
            if use_bn
            else None
        )
        if dec_att is DecoderAttentionType.ASPP:
            self.dec_att: ASPP | ASPPDeformable | None = ASPP(
                in_channels=mid_ch, use_bn=use_bn, dtype=dtype, rngs=rngs
            )
        elif dec_att is DecoderAttentionType.ASPP_DEFORMABLE:
            self.dec_att = ASPPDeformable(in_channels=mid_ch, use_bn=use_bn, dtype=dtype, rngs=rngs)
        else:
            self.dec_att = None

        self.conv_out = nnx.Conv(
            in_features=mid_ch,
            out_features=out_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn_out: nnx.BatchNorm | None = (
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
        x = self.conv_in(x)
        if self.bn_in is not None:
            x = self.bn_in(x, use_running_average=not train)
        x = nnx.relu(x)
        if self.dec_att is not None:
            x = self.dec_att(x, train=train)
        x = self.conv_out(x)
        if self.bn_out is not None:
            x = self.bn_out(x, use_running_average=not train)
        return x


class ResBlk(nnx.Module):
    """Residual BiRefNet decoder block adding a ``1x1`` skip projection to :class:`BasicDecBlk`.

    Args:
        in_channels: Input feature channels.
        out_channels: Output feature channels; defaults to ``in_channels``.
        inter_channels: Intermediate channel width when ``dec_channels_inter=FIXED``.
        dec_channels_inter: Fixed or adaptive intermediate channel width policy.
        dec_att: Embedded multi-scale context module.
        use_bn: Whether to include BatchNorm layers.
        dtype: Compute dtype.
        rngs: NNX RNG collection.
    """

    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int | None = None,
        *,
        inter_channels: int = 64,
        dec_channels_inter: DecoderChannelsInter = DecoderChannelsInter.FIXED,
        dec_att: DecoderAttentionType = DecoderAttentionType.ASPP_DEFORMABLE,
        use_bn: bool = True,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        out_ch = in_channels if out_channels is None else out_channels
        mid_ch = _resolve_inter_channels(in_channels, inter_channels, dec_channels_inter)
        self.conv_in = nnx.Conv(
            in_features=in_channels,
            out_features=mid_ch,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn_in: nnx.BatchNorm | None = (
            nnx.BatchNorm(
                num_features=mid_ch,
                momentum=0.9,
                epsilon=1e-5,
                use_fast_variance=False,
                dtype=dtype,
                rngs=rngs,
            )
            if use_bn
            else None
        )
        if dec_att is DecoderAttentionType.ASPP:
            self.dec_att: ASPP | ASPPDeformable | None = ASPP(
                in_channels=mid_ch, use_bn=use_bn, dtype=dtype, rngs=rngs
            )
        elif dec_att is DecoderAttentionType.ASPP_DEFORMABLE:
            self.dec_att = ASPPDeformable(in_channels=mid_ch, use_bn=use_bn, dtype=dtype, rngs=rngs)
        else:
            self.dec_att = None

        self.conv_out = nnx.Conv(
            in_features=mid_ch,
            out_features=out_ch,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.bn_out: nnx.BatchNorm | None = (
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
        self.conv_resi = nnx.Conv(
            in_features=in_channels,
            out_features=out_ch,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="VALID",
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        shortcut = self.conv_resi(x)
        h = self.conv_in(x)
        if self.bn_in is not None:
            h = self.bn_in(h, use_running_average=not train)
        h = nnx.relu(h)
        if self.dec_att is not None:
            h = self.dec_att(h, train=train)
        h = self.conv_out(h)
        if self.bn_out is not None:
            h = self.bn_out(h, use_running_average=not train)
        return h + shortcut


class BasicLatBlk(nnx.Module):
    """Lateral 1x1 projection block aligning encoder channels to decoder stages."""

    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int = 64,
        *,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=((padding, padding), (padding, padding)),
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.conv(x)


class SimpleConvs(nnx.Module):
    """Two-layer linear 3x3 convolution block encoding multi-scale image patches."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        inter_channels: int = 64,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv1 = nnx.Conv(
            in_features=in_channels,
            out_features=inter_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.conv_out = nnx.Conv(
            in_features=inter_channels,
            out_features=out_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.conv_out(self.conv1(x))
