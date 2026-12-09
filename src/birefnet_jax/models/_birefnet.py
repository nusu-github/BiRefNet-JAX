"""BiRefNet v1 architecture implemented natively on Flax NNX (NHWC layout)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx

from birefnet_jax.backbones._pvt_v2 import (
    PVTv2,
    PVTv2Config,
    pvt_v2_b0,
    pvt_v2_b1,
    pvt_v2_b2,
    pvt_v2_b5,
)
from birefnet_jax.backbones._swin import (
    SwinConfig,
    SwinTransformer,
    swin_v1_b,
    swin_v1_l,
    swin_v1_s,
    swin_v1_t,
)
from birefnet_jax.models._aspp import (
    ASPP,
    ASPPDeformable,
    _ASPPModule,
    _ASPPModuleDeformable,
    _GlobalAvgPoolBlock,
    conv_bn_forward,
    fold_conv_bn_inplace,
)
from birefnet_jax.models._blocks import (
    BasicDecBlk,
    BasicLatBlk,
    DecoderAttentionType,
    DecoderChannelsInter,
    ResBlk,
    SimpleConvs,
)
from birefnet_jax.models._deform_conv import can_fuse_conv_weights, unwrap_conv_kernel
from birefnet_jax.models._interpolate import bilinear_resize
from birefnet_jax.types import Precision

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)
# Cap full-resolution ipt_blk1 intermediate 64-channel buffer to 64 MiB per spatial strip so
# 2048x2048 (512 MiB FP16 / 1.0 GiB FP32) and 1440x2560 (450 MiB FP16) run in ~32 MiB strips
# via jax.lax.map without ever materializing a full-res 64-channel tensor (J-DOCUMENTED-MAGIC).
_MAX_IPT_STRIP_BYTES: int = 64 * 1024 * 1024


class BackboneName(StrEnum):
    """Supported BiRefNet v1 vision backbone identifiers."""

    SWIN_V1_T = "swin_v1_t"
    SWIN_V1_S = "swin_v1_s"
    SWIN_V1_B = "swin_v1_b"
    SWIN_V1_L = "swin_v1_l"
    PVT_V2_B0 = "pvt_v2_b0"
    PVT_V2_B1 = "pvt_v2_b1"
    PVT_V2_B2 = "pvt_v2_b2"
    PVT_V2_B5 = "pvt_v2_b5"


class MultiScaleInputMode(StrEnum):
    """How half-resolution pyramid backbone features are fused with full-resolution features."""

    NONE = ""
    ADD = "add"
    CAT = "cat"


class SqueezeBlockType(StrEnum):
    """Bottleneck squeeze module configuration between encoder and decoder."""

    NONE = ""
    BASIC_DEC_BLK_X1 = "BasicDecBlk_x1"
    RES_BLK_X4 = "ResBlk_x4"
    ASPP_X3 = "ASPP_x3"
    ASPP_DEFORMABLE_X3 = "ASPPDeformable_x3"


class DecoderBlockType(StrEnum):
    """Decoder stage refinement block type."""

    BASIC_DEC_BLK = "BasicDecBlk"
    RES_BLK = "ResBlk"


_BACKBONE_BASE_CHANNELS: dict[BackboneName, tuple[int, int, int, int]] = {
    BackboneName.SWIN_V1_L: (1536, 768, 384, 192),
    BackboneName.SWIN_V1_B: (1024, 512, 256, 128),
    BackboneName.SWIN_V1_S: (768, 384, 192, 96),
    BackboneName.SWIN_V1_T: (768, 384, 192, 96),
    BackboneName.PVT_V2_B5: (512, 320, 128, 64),
    BackboneName.PVT_V2_B2: (512, 320, 128, 64),
    BackboneName.PVT_V2_B1: (512, 320, 128, 64),
    BackboneName.PVT_V2_B0: (256, 160, 64, 32),
}


@dataclass(frozen=True, slots=True)
class BiRefNetConfig:
    """Frozen configuration for :class:`BiRefNet`.

    Defaults match the official HuggingFace ``ZhengPeng7/BiRefNet`` release
    (``swin_v1_l``, ``mul_scl_ipt="cat"``, ``cxt_num=3``, ``ASPPDeformable``,
    ``BasicDecBlk_x1`` squeeze, ``dec_ipt=True``, ``dec_ipt_split=True``,
    ``ms_supervision=True``, ``out_ref=True``).

    Attributes:
        backbone: Backbone preset name.
        backbone_config: Optional explicit :class:`SwinConfig` or :class:`PVTv2Config`
            overriding the preset derived from ``backbone``.
        mul_scl_ipt: Multi-scale input fusion mode (``NONE``, ``ADD``, or ``CAT``).
        cxt_num: Number of encoder skip maps (0..3) concatenated into stage-4 context.
        dec_att: Embedded context module inside decoder blocks.
        squeeze_block: Bottleneck squeeze module stack.
        dec_blk: Decoder block class (``BasicDecBlk`` or ``ResBlk``).
        dec_channels_inter: Decoder intermediate width rule (``fixed`` = 64 or ``adap`` = C/4).
        dec_ipt: Whether to inject multi-scale input image patches into every decoder stage.
        dec_ipt_split: Whether to split input images into spatial patches before ``ipt_blk``.
        ms_supervision: Whether to attach multi-scale auxiliary prediction heads.
        out_ref: Whether to attach Gradient-guided Decoder Training (GDT) attention and heads.
        use_bn: Whether to include BatchNorm layers in decoder, ASPP, and GDT blocks.
        auxiliary_classification: Whether to attach the DIS5K auxiliary classification head.
        num_classes: Number of classes for ``auxiliary_classification`` (upstream DIS5K: 218).
        precision: Compute precision (``FLOAT32``, ``FLOAT16``, or ``BFLOAT16``).
        remat: Whether to checkpoint backbone blocks and decoder stages during training.
    """

    backbone: BackboneName = BackboneName.SWIN_V1_L
    backbone_config: SwinConfig | PVTv2Config | None = None
    mul_scl_ipt: MultiScaleInputMode = MultiScaleInputMode.CAT
    cxt_num: int = 3
    dec_att: DecoderAttentionType = DecoderAttentionType.ASPP_DEFORMABLE
    squeeze_block: SqueezeBlockType = SqueezeBlockType.BASIC_DEC_BLK_X1
    dec_blk: DecoderBlockType = DecoderBlockType.BASIC_DEC_BLK
    dec_channels_inter: DecoderChannelsInter = DecoderChannelsInter.FIXED
    dec_ipt: bool = True
    dec_ipt_split: bool = True
    ms_supervision: bool = True
    out_ref: bool = True
    use_bn: bool = True
    auxiliary_classification: bool = False
    num_classes: int = 218
    precision: Precision = Precision.FLOAT32
    remat: bool = False

    def __post_init__(self) -> None:
        if not (0 <= self.cxt_num <= 3):
            msg = f"cxt_num must be in [0, 3], got {self.cxt_num}."
            raise ValueError(msg)
        if self.out_ref and not self.ms_supervision:
            msg = "out_ref=True requires ms_supervision=True."
            raise ValueError(msg)

    @property
    def lateral_channels(self) -> tuple[int, int, int, int]:
        """Decoder input channel widths from deepest (x4) to shallowest (x1)."""
        if self.backbone_config is not None:
            out_ch = self.backbone_config.out_channels
            if len(out_ch) != 4:
                msg = f"Backbone must output 4 stages, got {len(out_ch)}."
                raise ValueError(msg)
            base = (out_ch[3], out_ch[2], out_ch[1], out_ch[0])
        else:
            base = _BACKBONE_BASE_CHANNELS[self.backbone]
        if self.mul_scl_ipt is MultiScaleInputMode.CAT:
            return (base[0] * 2, base[1] * 2, base[2] * 2, base[3] * 2)
        return base

    @property
    def cxt_channels(self) -> tuple[int, ...]:
        """Channel widths of the encoder context skip maps concatenated onto ``x4``."""
        if self.cxt_num == 0:
            return ()
        ch = self.lateral_channels
        # ch[1:][::-1] == (C_x1, C_x2, C_x3)
        ordered = (ch[3], ch[2], ch[1])
        return ordered[-self.cxt_num :]


def birefnet_swin_l_config(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> BiRefNetConfig:
    """Create the standard BiRefNet (Swin-Large) configuration."""
    return BiRefNetConfig(
        backbone=BackboneName.SWIN_V1_L,
        precision=precision,
        remat=remat,
    )


def birefnet_swin_t_config(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> BiRefNetConfig:
    """Create the ``BiRefNet_lite`` (Swin-Tiny) configuration."""
    return BiRefNetConfig(
        backbone=BackboneName.SWIN_V1_T,
        precision=precision,
        remat=remat,
    )


def birefnet_pvt_b2_config(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> BiRefNetConfig:
    """Create the BiRefNet PVT v2 B2 configuration."""
    return BiRefNetConfig(
        backbone=BackboneName.PVT_V2_B2,
        precision=precision,
        remat=remat,
    )


class BiRefNetOutput(NamedTuple):
    """Structured output of :class:`BiRefNet`.

    Attributes:
        preds: Tuple of segmentation logit maps in NHWC ``(B, H_k, W_k, 1)``.
            Contains ``(p1_out,)`` in eval mode or when ``ms_supervision=False``,
            and ``(m4, m3, m2, p1_out)`` in training mode with ``ms_supervision=True``.
        gdt_preds: Tuple of 3 gradient prediction maps ``(g4, g3, g2)`` during
            training when ``out_ref=True``; empty tuple otherwise.
        gdt_labels: Tuple of 3 full-resolution gradient supervision labels ``(l4, l3, l2)``
            during training when ``out_ref=True``; empty tuple otherwise.
        class_logits: Auxiliary classification logits ``(B, num_classes)`` during
            training when ``auxiliary_classification=True``; ``None`` otherwise.
    """

    preds: tuple[jax.Array, ...]
    gdt_preds: tuple[jax.Array, ...] = ()
    gdt_labels: tuple[jax.Array, ...] = ()
    class_logits: jax.Array | None = None


def _build_backbone(
    config: BiRefNetConfig,
    *,
    rngs: nnx.Rngs,
) -> SwinTransformer | PVTv2:
    if config.backbone_config is not None:
        bb_cfg = replace(config.backbone_config, precision=config.precision, remat=config.remat)
        if isinstance(bb_cfg, SwinConfig):
            return SwinTransformer(bb_cfg, rngs=rngs)
        return PVTv2(bb_cfg, rngs=rngs)

    swin_builders = {
        BackboneName.SWIN_V1_T: swin_v1_t,
        BackboneName.SWIN_V1_S: swin_v1_s,
        BackboneName.SWIN_V1_B: swin_v1_b,
        BackboneName.SWIN_V1_L: swin_v1_l,
    }
    if config.backbone in swin_builders:
        return SwinTransformer(
            swin_builders[config.backbone](precision=config.precision, remat=config.remat),
            rngs=rngs,
        )

    pvt_builders = {
        BackboneName.PVT_V2_B0: pvt_v2_b0,
        BackboneName.PVT_V2_B1: pvt_v2_b1,
        BackboneName.PVT_V2_B2: pvt_v2_b2,
        BackboneName.PVT_V2_B5: pvt_v2_b5,
    }
    return PVTv2(
        pvt_builders[config.backbone](precision=config.precision, remat=config.remat),
        rngs=rngs,
    )


def _image2patches_nhwc(image: jax.Array, ref_hw: tuple[int, int]) -> jax.Array:
    """Split NHWC image ``(B, H, W, C)`` into channel-stacked patches matching upstream einops.

    Matches upstream ``rearrange(x, 'b c (hg h) (wg w) -> b (c hg wg) h w')``:
    the channel ordering is ``(c, hg, wg)`` (input channel outermost).

    Args:
        image: Input image tensor ``(B, H, W, C)``.
        ref_hw: Reference spatial size ``(h_ref, w_ref)`` determining ``grid_h = H // h_ref``
            and ``grid_w = W // w_ref``.

    Returns:
        Patch tensor of shape ``(B, H // grid_h, W // grid_w, C * grid_h * grid_w)``.

    Raises:
        ValueError: If ``H`` or ``W`` is not evenly divisible by ``grid_h`` or ``grid_w``.
    """
    b, h_img, w_img, c = image.shape
    h_ref, w_ref = ref_hw
    grid_h = h_img // h_ref
    grid_w = w_img // w_ref
    if grid_h <= 0 or grid_w <= 0 or h_img % grid_h != 0 or w_img % grid_w != 0:
        msg = (
            f"Image spatial size ({h_img}, {w_img}) is incompatible with "
            f"reference size ({h_ref}, {w_ref}) for dec_ipt_split=True."
        )
        raise ValueError(msg)
    patch_h = h_img // grid_h
    patch_w = w_img // grid_w
    x = image.reshape(b, grid_h, patch_h, grid_w, patch_w, c)
    # Transpose to (B, patch_h, patch_w, C, grid_h, grid_w) for exact (c, hg, wg) channel order.
    x = jnp.transpose(x, (0, 2, 4, 5, 1, 3))
    return x.reshape(b, patch_h, patch_w, c * grid_h * grid_w)


def _laplacian_5x5_nhwc(gray: jax.Array) -> jax.Array:
    """Compute Kornia-exact L1-normalized 5x5 Laplacian with reflect border padding.

    Matches ``kornia.filters.laplacian(gray, kernel_size=5)``: off-center entries
    are ``+1/48`` and the center entry is ``-24/48 = -0.5``.

    Args:
        gray: Single-channel NHWC tensor ``(B, H, W, 1)``.

    Returns:
        Laplacian edge response of shape ``(B, H, W, 1)`` with the same dtype as ``gray``.
    """
    kernel = jnp.ones((5, 5, 1, 1), dtype=jnp.float32)
    kernel = kernel.at[2, 2, 0, 0].set(-24.0) / 48.0
    padded = jnp.pad(gray.astype(jnp.float32), ((0, 0), (2, 2), (2, 2), (0, 0)), mode="reflect")
    out = jax.lax.conv_general_dilated(
        padded,
        kernel,
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return out.astype(gray.dtype)


class _GdtConvBlock(nnx.Module):
    """GDT feature extractor: Conv3x3(C -> 16) -> optional BatchNorm -> ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 16,
        *,
        use_bn: bool = True,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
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
        x = conv_bn_forward(self.conv, self.bn, x, train=train)
        return nnx.relu(x)


def _make_decoder_block(
    config: BiRefNetConfig,
    in_channels: int,
    out_channels: int,
    *,
    dtype: jnp.dtype,
    rngs: nnx.Rngs,
) -> BasicDecBlk | ResBlk:
    if config.dec_blk is DecoderBlockType.RES_BLK:
        return ResBlk(
            in_channels=in_channels,
            out_channels=out_channels,
            dec_channels_inter=config.dec_channels_inter,
            dec_att=config.dec_att,
            use_bn=config.use_bn,
            dtype=dtype,
            rngs=rngs,
        )
    return BasicDecBlk(
        in_channels=in_channels,
        out_channels=out_channels,
        dec_channels_inter=config.dec_channels_inter,
        dec_att=config.dec_att,
        use_bn=config.use_bn,
        dtype=dtype,
        rngs=rngs,
    )


@nnx.remat(static_argnums=(2,))
def _call_dec_block_remat(
    blk: BasicDecBlk | ResBlk | ASPP | ASPPDeformable,
    x: jax.Array,
    train: bool,
) -> jax.Array:
    return blk(x, train=train)


class Decoder(nnx.Module):
    """BiRefNet 4-stage hierarchical decoder with patch injection and GDT attention.

    Args:
        config: Parent :class:`BiRefNetConfig`.
        channels: Four encoder output widths ordered ``(C_x4, C_x3, C_x2, C_x1)``.
        rngs: NNX RNG collection.
    """

    def __init__(
        self,
        config: BiRefNetConfig,
        channels: tuple[int, int, int, int],
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.config = config
        dtype = config.precision.to_dtype()

        if config.dec_ipt:
            ipt_in_channels = (3072, 768, 192, 48, 3) if config.dec_ipt_split else (3, 3, 3, 3, 3)
            ipt_out_channels = tuple(c // 8 for c in channels)
            self.ipt_blk5: SimpleConvs | None = SimpleConvs(
                ipt_in_channels[0], ipt_out_channels[0], inter_channels=64, dtype=dtype, rngs=rngs
            )
            self.ipt_blk4: SimpleConvs | None = SimpleConvs(
                ipt_in_channels[1], ipt_out_channels[0], inter_channels=64, dtype=dtype, rngs=rngs
            )
            self.ipt_blk3: SimpleConvs | None = SimpleConvs(
                ipt_in_channels[2], ipt_out_channels[1], inter_channels=64, dtype=dtype, rngs=rngs
            )
            self.ipt_blk2: SimpleConvs | None = SimpleConvs(
                ipt_in_channels[3], ipt_out_channels[2], inter_channels=64, dtype=dtype, rngs=rngs
            )
            self.ipt_blk1: SimpleConvs | None = SimpleConvs(
                ipt_in_channels[4], ipt_out_channels[3], inter_channels=64, dtype=dtype, rngs=rngs
            )
        else:
            ipt_out_channels = (0, 0, 0, 0)
            self.ipt_blk5 = None
            self.ipt_blk4 = None
            self.ipt_blk3 = None
            self.ipt_blk2 = None
            self.ipt_blk1 = None

        dec_out_channels = (channels[1], channels[2], channels[3], channels[3] // 2)
        if config.dec_ipt:
            dec_in_channels = tuple(channels[i] + ipt_out_channels[max(0, i - 1)] for i in range(4))
        else:
            dec_in_channels = channels

        self.decoder_block4 = _make_decoder_block(
            config, dec_in_channels[0], dec_out_channels[0], dtype=dtype, rngs=rngs
        )
        self.decoder_block3 = _make_decoder_block(
            config, dec_in_channels[1], dec_out_channels[1], dtype=dtype, rngs=rngs
        )
        self.decoder_block2 = _make_decoder_block(
            config, dec_in_channels[2], dec_out_channels[2], dtype=dtype, rngs=rngs
        )
        self.decoder_block1 = _make_decoder_block(
            config, dec_in_channels[3], dec_out_channels[3], dtype=dtype, rngs=rngs
        )
        self.conv_out1 = nnx.Conv(
            in_features=dec_out_channels[3] + (ipt_out_channels[3] if config.dec_ipt else 0),
            out_features=1,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="VALID",
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )

        self.lateral_block4 = BasicLatBlk(channels[1], dec_out_channels[0], dtype=dtype, rngs=rngs)
        self.lateral_block3 = BasicLatBlk(channels[2], dec_out_channels[1], dtype=dtype, rngs=rngs)
        self.lateral_block2 = BasicLatBlk(channels[3], dec_out_channels[2], dtype=dtype, rngs=rngs)

        if config.ms_supervision:
            self.conv_ms_spvn_4: nnx.Conv | None = nnx.Conv(
                dec_out_channels[0], 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
            self.conv_ms_spvn_3: nnx.Conv | None = nnx.Conv(
                dec_out_channels[1], 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
            self.conv_ms_spvn_2: nnx.Conv | None = nnx.Conv(
                dec_out_channels[2], 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
        else:
            self.conv_ms_spvn_4 = None
            self.conv_ms_spvn_3 = None
            self.conv_ms_spvn_2 = None

        if config.ms_supervision and config.out_ref:
            gdt_ch = 16
            self.gdt_convs_4: _GdtConvBlock | None = _GdtConvBlock(
                dec_out_channels[0], gdt_ch, use_bn=config.use_bn, dtype=dtype, rngs=rngs
            )
            self.gdt_convs_3: _GdtConvBlock | None = _GdtConvBlock(
                dec_out_channels[1], gdt_ch, use_bn=config.use_bn, dtype=dtype, rngs=rngs
            )
            self.gdt_convs_2: _GdtConvBlock | None = _GdtConvBlock(
                dec_out_channels[2], gdt_ch, use_bn=config.use_bn, dtype=dtype, rngs=rngs
            )
            self.gdt_convs_pred_4: nnx.Conv | None = nnx.Conv(
                gdt_ch, 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
            self.gdt_convs_pred_3: nnx.Conv | None = nnx.Conv(
                gdt_ch, 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
            self.gdt_convs_pred_2: nnx.Conv | None = nnx.Conv(
                gdt_ch, 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
            self.gdt_convs_attn_4: nnx.Conv | None = nnx.Conv(
                gdt_ch, 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
            self.gdt_convs_attn_3: nnx.Conv | None = nnx.Conv(
                gdt_ch, 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
            self.gdt_convs_attn_2: nnx.Conv | None = nnx.Conv(
                gdt_ch, 1, kernel_size=(1, 1), padding="VALID", dtype=dtype, rngs=rngs
            )
        else:
            self.gdt_convs_4 = None
            self.gdt_convs_3 = None
            self.gdt_convs_2 = None
            self.gdt_convs_pred_4 = None
            self.gdt_convs_pred_3 = None
            self.gdt_convs_pred_2 = None
            self.gdt_convs_attn_4 = None
            self.gdt_convs_attn_3 = None
            self.gdt_convs_attn_2 = None

    def _inject_ipt(
        self,
        feat: jax.Array,
        image: jax.Array,
        ipt_blk: SimpleConvs | None,
    ) -> jax.Array:
        if not self.config.dec_ipt or ipt_blk is None:
            return feat
        target_hw = (feat.shape[1], feat.shape[2])
        patches = _image2patches_nhwc(image, target_hw) if self.config.dec_ipt_split else image
        patches = bilinear_resize(patches, target_hw, align_corners=True)
        return jnp.concatenate([feat, ipt_blk(patches)], axis=-1)

    def _run_dec(self, blk: BasicDecBlk | ResBlk, x: jax.Array, train: bool) -> jax.Array:
        if self.config.remat and train:
            return _call_dec_block_remat(blk, x, train)
        return blk(x, train=train)

    def _predict_final(self, p1: jax.Array, image: jax.Array, *, train: bool = False) -> jax.Array:
        """Compute full-resolution ``conv_out1`` output with bounded strip memory.

        Exploits exact linearity of ``1x1`` ``conv_out1``, ``bilinear_resize``, and
        ``ipt_blk1`` (two linear ``3x3`` convs with no activation) for both unquantized and
        quantized ``QArray`` parameters:
        1. Projects ``p1`` (``C_p1 -> 1``) at ``H/4 x W/4`` before resizing only 1 channel
           (saving 1.5 GiB FP16 / 3.0 GiB FP32 at ``2048x2048``).
        2. Contracts ``ipt_blk1.conv_out`` (``64 -> C_ipt``) with ``conv_out1`` (``C_ipt -> 1``)
           into a ``3x3`` ``64 -> 1`` kernel and tiles ``ipt_blk1`` into horizontal row strips
           when ``B * H * W * 64`` exceeds ``_MAX_IPT_STRIP_BYTES``.
        """
        # During Qwix's initial 64x64 parameter-discovery trace or simulated/QAT modes, execute
        # standard submodule calls so Qwix intercepts every Conv cleanly.
        can_fuse_final = can_fuse_conv_weights(self.conv_out1) and (
            not self.config.dec_ipt
            or self.ipt_blk1 is None
            or (
                can_fuse_conv_weights(self.ipt_blk1.conv1)
                and can_fuse_conv_weights(self.ipt_blk1.conv_out)
            )
        )
        if not can_fuse_final:
            p1_up = bilinear_resize(p1, (image.shape[1], image.shape[2]), align_corners=True)
            p1_up = self._inject_ipt(p1_up, image, self.ipt_blk1)
            return self.conv_out1(p1_up)

        c_p1 = p1.shape[-1]
        dtype = p1.dtype
        b, h_img, w_img, img_ch = image.shape
        w_full = unwrap_conv_kernel(self.conv_out1).astype(dtype)[0, 0]
        bias_out: jax.Array | None = (
            self.conv_out1.bias[...].astype(dtype) if self.conv_out1.bias is not None else None
        )

        # Project p1 at 1/4 resolution before 1-channel bilinear upsampling.
        p1_proj = jnp.dot(p1, w_full[:c_p1])
        out = bilinear_resize(p1_proj, (h_img, w_img), align_corners=True)

        if self.config.dec_ipt and self.ipt_blk1 is not None:
            w_ipt = w_full[c_p1:]  # (C_ipt, 1)
            img_typed = image.astype(dtype)
            k1 = unwrap_conv_kernel(self.ipt_blk1.conv1).astype(dtype)
            b1 = (
                self.ipt_blk1.conv1.bias[...].astype(dtype)
                if self.ipt_blk1.conv1.bias is not None
                else None
            )
            k2 = unwrap_conv_kernel(self.ipt_blk1.conv_out).astype(dtype)
            k_fused = jnp.einsum("hwio,oj->hwij", k2, w_ipt)
            if self.ipt_blk1.conv_out.bias is not None:
                b_ipt = jnp.dot(self.ipt_blk1.conv_out.bias[...].astype(dtype), w_ipt)
                bias_out = b_ipt if bias_out is None else bias_out + b_ipt

            inter_ch = k1.shape[-1]
            itemsize = jnp.dtype(dtype).itemsize
            bytes_per_row = max(1, b * w_img * inter_ch * itemsize)
            if bytes_per_row * h_img <= _MAX_IPT_STRIP_BYTES:
                h_ipt = jax.lax.conv_general_dilated(
                    img_typed,
                    k1,
                    window_strides=(1, 1),
                    padding=((1, 1), (1, 1)),
                    dimension_numbers=("NHWC", "HWIO", "NHWC"),
                )
                if b1 is not None:
                    h_ipt = h_ipt + b1[None, None, None, :]
                ipt_proj = jax.lax.conv_general_dilated(
                    h_ipt,
                    k_fused,
                    window_strides=(1, 1),
                    padding=((1, 1), (1, 1)),
                    dimension_numbers=("NHWC", "HWIO", "NHWC"),
                )
            else:
                raw_tile = max(1, min(h_img, _MAX_IPT_STRIP_BYTES // bytes_per_row))
                tile_h = max(32, (raw_tile // 32) * 32) if raw_tile >= 32 else raw_tile
                num_tiles = (h_img + tile_h - 1) // tile_h
                padded_h = num_tiles * tile_h
                img_pad = jnp.pad(
                    img_typed,
                    ((0, 0), (2, 2 + (padded_h - h_img)), (1, 1), (0, 0)),
                )
                local_r = jnp.arange(tile_h + 2, dtype=jnp.int32) - 1

                def _ipt_strip(start: jax.Array) -> jax.Array:
                    strip = jax.lax.dynamic_slice(
                        img_pad,
                        (0, start, 0, 0),
                        (b, tile_h + 4, w_img + 2, img_ch),
                    )
                    h1_s = jax.lax.conv_general_dilated(
                        strip,
                        k1,
                        window_strides=(1, 1),
                        padding="VALID",
                        dimension_numbers=("NHWC", "HWIO", "NHWC"),
                    )
                    if b1 is not None:
                        h1_s = h1_s + b1[None, None, None, :]
                    r_coords = start + local_r
                    valid_r = (r_coords >= 0) & (r_coords < h_img)
                    h1_s = jnp.where(
                        valid_r[None, :, None, None],
                        h1_s,
                        jnp.asarray(0.0, dtype=h1_s.dtype),
                    )
                    h1_wpad = jnp.pad(h1_s, ((0, 0), (0, 0), (1, 1), (0, 0)))
                    return jax.lax.conv_general_dilated(
                        h1_wpad,
                        k_fused,
                        window_strides=(1, 1),
                        padding="VALID",
                        dimension_numbers=("NHWC", "HWIO", "NHWC"),
                    )

                step_fn = jax.checkpoint(_ipt_strip) if train else _ipt_strip
                starts = jnp.arange(num_tiles, dtype=jnp.int32) * tile_h
                strips = jax.lax.map(step_fn, starts)
                ipt_proj = jnp.transpose(strips, (1, 0, 2, 3, 4)).reshape(b, padded_h, w_img, 1)[
                    :, :h_img, :, :
                ]

            out = out + ipt_proj

        if bias_out is not None:
            out = out + bias_out[None, None, None, :]
        return out

    def __call__(
        self,
        image: jax.Array,
        x1: jax.Array,
        x2: jax.Array,
        x3: jax.Array,
        x4: jax.Array,
        *,
        gdt_gt: jax.Array | None = None,
        train: bool = False,
    ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        """Decode multi-scale encoder features into segmentation and GDT maps."""
        outs: list[jax.Array] = []
        gdt_preds: list[jax.Array] = []
        gdt_labels: list[jax.Array] = []

        # Stage 4
        h4 = self._inject_ipt(x4, image, self.ipt_blk5)
        p4 = self._run_dec(self.decoder_block4, h4, train)
        m4 = (
            self.conv_ms_spvn_4(p4)
            if (self.config.ms_supervision and train and self.conv_ms_spvn_4 is not None)
            else None
        )
        if (
            self.config.out_ref
            and self.gdt_convs_4 is not None
            and self.gdt_convs_attn_4 is not None
        ):
            p4_gdt = self.gdt_convs_4(p4, train=train)
            if (
                train
                and gdt_gt is not None
                and m4 is not None
                and self.gdt_convs_pred_4 is not None
            ):
                gdt_labels.append(
                    gdt_gt
                    * bilinear_resize(m4, (gdt_gt.shape[1], gdt_gt.shape[2]), align_corners=True)
                )
                gdt_preds.append(self.gdt_convs_pred_4(p4_gdt))
            p4 = p4 * jax.nn.sigmoid(self.gdt_convs_attn_4(p4_gdt))

        # Stage 3
        up4 = bilinear_resize(p4, (x3.shape[1], x3.shape[2]), align_corners=True)
        h3 = up4 + self.lateral_block4(x3)
        h3 = self._inject_ipt(h3, image, self.ipt_blk4)
        p3 = self._run_dec(self.decoder_block3, h3, train)
        m3 = (
            self.conv_ms_spvn_3(p3)
            if (self.config.ms_supervision and train and self.conv_ms_spvn_3 is not None)
            else None
        )
        if (
            self.config.out_ref
            and self.gdt_convs_3 is not None
            and self.gdt_convs_attn_3 is not None
        ):
            p3_gdt = self.gdt_convs_3(p3, train=train)
            if (
                train
                and gdt_gt is not None
                and m3 is not None
                and self.gdt_convs_pred_3 is not None
            ):
                gdt_labels.append(
                    gdt_gt
                    * bilinear_resize(m3, (gdt_gt.shape[1], gdt_gt.shape[2]), align_corners=True)
                )
                gdt_preds.append(self.gdt_convs_pred_3(p3_gdt))
            p3 = p3 * jax.nn.sigmoid(self.gdt_convs_attn_3(p3_gdt))

        # Stage 2
        up3 = bilinear_resize(p3, (x2.shape[1], x2.shape[2]), align_corners=True)
        h2 = up3 + self.lateral_block3(x2)
        h2 = self._inject_ipt(h2, image, self.ipt_blk3)
        p2 = self._run_dec(self.decoder_block2, h2, train)
        m2 = (
            self.conv_ms_spvn_2(p2)
            if (self.config.ms_supervision and train and self.conv_ms_spvn_2 is not None)
            else None
        )
        if (
            self.config.out_ref
            and self.gdt_convs_2 is not None
            and self.gdt_convs_attn_2 is not None
        ):
            p2_gdt = self.gdt_convs_2(p2, train=train)
            if (
                train
                and gdt_gt is not None
                and m2 is not None
                and self.gdt_convs_pred_2 is not None
            ):
                gdt_labels.append(
                    gdt_gt
                    * bilinear_resize(m2, (gdt_gt.shape[1], gdt_gt.shape[2]), align_corners=True)
                )
                gdt_preds.append(self.gdt_convs_pred_2(p2_gdt))
            p2 = p2 * jax.nn.sigmoid(self.gdt_convs_attn_2(p2_gdt))

        # Stage 1
        up2 = bilinear_resize(p2, (x1.shape[1], x1.shape[2]), align_corners=True)
        h1 = up2 + self.lateral_block2(x1)
        h1 = self._inject_ipt(h1, image, self.ipt_blk2)
        p1 = self._run_dec(self.decoder_block1, h1, train)
        p1_out = self._predict_final(p1, image, train=train)

        if (
            self.config.ms_supervision
            and train
            and m4 is not None
            and m3 is not None
            and m2 is not None
        ):
            outs.extend([m4, m3, m2])
        outs.append(p1_out)
        return tuple(outs), tuple(gdt_preds), tuple(gdt_labels)


class BiRefNet(nnx.Module):
    """Bilateral Reference Network (BiRefNet v1) in Flax NNX (NHWC).

    Preconditions:
        Input ``x`` has shape ``(B, H, W, 3)`` in NHWC layout. When
        ``config.dec_ipt=True`` and ``config.dec_ipt_split=True``, ``H`` and ``W``
        must be divisible by ``32`` (e.g. ``256``, ``512``, ``1024``, ``2560x1440``).

    Args:
        config: Frozen :class:`BiRefNetConfig` controlling architecture and compute options.
        rngs: NNX RNG collection for parameter and dropout initialization.
    """

    def __init__(self, config: BiRefNetConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        dtype = config.precision.to_dtype()

        self.bb = _build_backbone(config, rngs=rngs)
        channels = config.lateral_channels
        cxt_channels = config.cxt_channels

        if config.auxiliary_classification:
            self.cls_head: nnx.Linear | None = nnx.Linear(
                channels[0], config.num_classes, dtype=dtype, rngs=rngs
            )
        else:
            self.cls_head = None

        squeeze_layers: list[BasicDecBlk | ResBlk | ASPP | ASPPDeformable] = []
        squeeze_in = channels[0] + sum(cxt_channels)
        if config.squeeze_block is SqueezeBlockType.BASIC_DEC_BLK_X1:
            squeeze_layers.append(
                BasicDecBlk(
                    squeeze_in,
                    channels[0],
                    dec_channels_inter=config.dec_channels_inter,
                    dec_att=config.dec_att,
                    use_bn=config.use_bn,
                    dtype=dtype,
                    rngs=rngs,
                )
            )
        elif config.squeeze_block is SqueezeBlockType.RES_BLK_X4:
            for idx in range(4):
                in_ch = squeeze_in if idx == 0 else channels[0]
                squeeze_layers.append(
                    ResBlk(
                        in_ch,
                        channels[0],
                        dec_channels_inter=config.dec_channels_inter,
                        dec_att=config.dec_att,
                        use_bn=config.use_bn,
                        dtype=dtype,
                        rngs=rngs,
                    )
                )
        elif config.squeeze_block is SqueezeBlockType.ASPP_X3:
            for idx in range(3):
                in_ch = squeeze_in if idx == 0 else channels[0]
                squeeze_layers.append(
                    ASPP(in_ch, channels[0], use_bn=config.use_bn, dtype=dtype, rngs=rngs)
                )
        elif config.squeeze_block is SqueezeBlockType.ASPP_DEFORMABLE_X3:
            for idx in range(3):
                in_ch = squeeze_in if idx == 0 else channels[0]
                squeeze_layers.append(
                    ASPPDeformable(in_ch, channels[0], use_bn=config.use_bn, dtype=dtype, rngs=rngs)
                )

        self.squeeze_module: nnx.List[BasicDecBlk | ResBlk | ASPP | ASPPDeformable] | None = (
            nnx.List(squeeze_layers) if squeeze_layers else None
        )
        self.decoder = Decoder(config, channels, rngs=rngs)

    def encode(
        self,
        x: jax.Array,
        *,
        train: bool = False,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array | None]:
        """Run the backbone, optional multi-scale input fusion, and context concatenation."""
        x = x.astype(self.config.precision.to_dtype())
        x1, x2, x3, x4 = self.bb(x, train=train)

        if self.config.mul_scl_ipt is not MultiScaleInputMode.NONE:
            h, w = x.shape[1], x.shape[2]
            x_pyr = bilinear_resize(x, (h // 2, w // 2), align_corners=True)
            x1_p, x2_p, x3_p, x4_p = self.bb(x_pyr, train=train)
            x1_up = bilinear_resize(x1_p, (x1.shape[1], x1.shape[2]), align_corners=True)
            x2_up = bilinear_resize(x2_p, (x2.shape[1], x2.shape[2]), align_corners=True)
            x3_up = bilinear_resize(x3_p, (x3.shape[1], x3.shape[2]), align_corners=True)
            x4_up = bilinear_resize(x4_p, (x4.shape[1], x4.shape[2]), align_corners=True)
            if self.config.mul_scl_ipt is MultiScaleInputMode.CAT:
                x1 = jnp.concatenate([x1, x1_up], axis=-1)
                x2 = jnp.concatenate([x2, x2_up], axis=-1)
                x3 = jnp.concatenate([x3, x3_up], axis=-1)
                x4 = jnp.concatenate([x4, x4_up], axis=-1)
            else:
                x1 = x1 + x1_up
                x2 = x2 + x2_up
                x3 = x3 + x3_up
                x4 = x4 + x4_up

        class_logits: jax.Array | None = None
        if train and self.config.auxiliary_classification and self.cls_head is not None:
            pooled = jnp.mean(x4, axis=(1, 2))
            class_logits = self.cls_head(pooled)

        if self.config.cxt_num > 0:
            x4_hw = (x4.shape[1], x4.shape[2])
            cxt_maps = (
                bilinear_resize(x1, x4_hw, align_corners=True),
                bilinear_resize(x2, x4_hw, align_corners=True),
                bilinear_resize(x3, x4_hw, align_corners=True),
            )[-self.config.cxt_num :]
            x4 = jnp.concatenate([*cxt_maps, x4], axis=-1)

        return (x1, x2, x3, x4), class_logits

    def __call__(self, x: jax.Array, *, train: bool = False) -> BiRefNetOutput:
        """Run BiRefNet forward pass on NHWC images ``(B, H, W, 3)``.

        Args:
            x: Input RGB image tensor of shape ``(B, H, W, 3)``.
            train: Explicit train/eval mode switch controlling BatchNorm running
                statistics, Dropout/DropPath, multi-scale supervision, and GDT outputs.

        Returns:
            :class:`BiRefNetOutput` containing segmentation logits and optional
            training supervision tensors.
        """
        x = x.astype(self.config.precision.to_dtype())
        (x1, x2, x3, x4), class_logits = self.encode(x, train=train)

        if self.squeeze_module is not None:
            for layer in self.squeeze_module:
                if self.config.remat and train:
                    x4 = _call_dec_block_remat(layer, x4, train)
                else:
                    x4 = layer(x4, train=train)

        gdt_gt: jax.Array | None = None
        if train and self.config.out_ref:
            gray = jnp.mean(x, axis=-1, keepdims=True)
            gdt_gt = _laplacian_5x5_nhwc(gray)

        preds, gdt_preds, gdt_labels = self.decoder(x, x1, x2, x3, x4, gdt_gt=gdt_gt, train=train)
        return BiRefNetOutput(
            preds=preds,
            gdt_preds=gdt_preds,
            gdt_labels=gdt_labels,
            class_logits=class_logits,
        )


_NORM_PATH_SEGMENTS: frozenset[str] = frozenset({"norm", "norm1", "norm2", "norms"})


def fold_eval_batch_norms[M: nnx.Module](model: M, *, inplace: bool = False) -> M:
    """Algebraically fold all eval-mode ``Conv + BatchNorm`` pairs into ``Conv`` weights.

    Eliminates ``BatchNorm`` running-statistic buffers and per-call runtime normalization ops
    while preserving exact floating-point inference semantics and preparing output-channel
    scales cleanly for data-free analytical weight quantization.

    Args:
        model: Target Flax NNX module (typically :class:`BiRefNet`).
        inplace: Mutate ``model`` directly when ``True``; clone ``model`` first when ``False``.

    Returns:
        Module with all supported ``Conv + BatchNorm`` pairs folded and ``bn`` attributes cleared.
    """
    target = model if inplace else nnx.clone(model)
    for _, mod in nnx.iter_modules(target):
        if isinstance(mod, (BasicDecBlk, ResBlk)):
            if mod.bn_in is not None and fold_conv_bn_inplace(mod.conv_in, mod.bn_in):
                mod.bn_in = None
            if mod.bn_out is not None and fold_conv_bn_inplace(mod.conv_out, mod.bn_out):
                mod.bn_out = None
        elif isinstance(mod, (_GlobalAvgPoolBlock, _GdtConvBlock)):
            if mod.bn is not None and fold_conv_bn_inplace(mod.conv, mod.bn):
                mod.bn = None
        elif isinstance(mod, _ASPPModule):
            if mod.bn is not None and fold_conv_bn_inplace(mod.atrous_conv, mod.bn):
                mod.bn = None
        elif isinstance(mod, _ASPPModuleDeformable):
            if mod.bn is not None and fold_conv_bn_inplace(mod.atrous_conv.regular_conv, mod.bn):
                mod.bn = None
        elif (
            isinstance(mod, (ASPP, ASPPDeformable))
            and mod.bn1 is not None
            and fold_conv_bn_inplace(mod.conv1, mod.bn1)
        ):
            mod.bn1 = None
    return target


def prepare_eval_state[M: nnx.Module](
    model: M,
    *,
    fold_bn: bool = True,
    inplace: bool = False,
) -> tuple[nnx.GraphDef[M], nnx.State]:
    """Fold eval ``BatchNorm`` layers, pre-cast weights to compute dtype, and split ``model``.

    For ``BiRefNet`` configured in ``float16`` or ``bfloat16``:
    1. Folds all ``Conv + BatchNorm`` pairs in exact ``float32`` (when ``fold_bn=True``).
    2. Casts all non-``LayerNorm`` ``Conv``/``Linear`` kernels, biases, and quantized ``QArray``
       scales once to ``model.config.precision``, halving parameter HBM footprint and avoiding
       per-call dtype conversion ops while keeping ``LayerNorm`` parameters and relative
       position bias tables in ``float32``.
    """
    eval_model = fold_eval_batch_norms(model, inplace=inplace) if fold_bn else model
    graphdef, state = nnx.split(eval_model)
    if not isinstance(eval_model, BiRefNet) or eval_model.config.precision is Precision.FLOAT32:
        return graphdef, state

    target_dtype = eval_model.config.precision.to_dtype()
    rebuilt: list[tuple[tuple[Any, ...], Any]] = []
    for path, val in nnx.to_flat_state(state):
        str_segs = tuple(str(seg) for seg in path)
        is_norm = any(seg in _NORM_PATH_SEGMENTS or seg.startswith("bn") for seg in str_segs)
        is_rel_pos = any("relative_position_bias_table" in seg for seg in str_segs)
        is_qvalue = str_segs[-1] in {"qvalue", "zero_point"}
        if not is_norm and not is_rel_pos and not is_qvalue:
            if isinstance(val, nnx.Variable):
                inner: Any = val.get_value()
                if isinstance(inner, jax.Array):
                    if (
                        jnp.issubdtype(inner.dtype, jnp.floating)
                        and jnp.dtype(inner.dtype).itemsize >= 2
                    ):
                        val = val.replace(value=inner.astype(target_dtype))
                else:
                    boxed_inner: Any = inner
                    sub_arr = getattr(boxed_inner, "array", None)
                    if sub_arr is not None and hasattr(sub_arr, "astype"):
                        val = val.replace(
                            value=boxed_inner.replace(array=sub_arr.astype(target_dtype))
                        )
            elif (
                isinstance(val, jax.Array)
                and jnp.issubdtype(val.dtype, jnp.floating)
                and str_segs[-1] == "scale"
            ):
                val = val.astype(target_dtype)
        rebuilt.append((path, val))
    new_state = nnx.from_flat_state(rebuilt)
    if inplace:
        nnx.update(eval_model, new_state)
    return graphdef, new_state
