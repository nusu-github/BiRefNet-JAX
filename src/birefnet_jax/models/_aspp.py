"""Atrous Spatial Pyramid Pooling (ASPP and ASPPDeformable) modules in Flax NNX."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from birefnet_jax.models._deform_conv import (
    DeformableConv2d,
    can_fuse_conv_weights,
    prepare_deform_padded_input,
    unwrap_conv_kernel,
)
from birefnet_jax.models._interpolate import bilinear_resize

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)


def bn_eval_affine(bn: nnx.BatchNorm) -> tuple[jax.Array, jax.Array]:
    """Compute exact eval-mode BatchNorm affine ``(scale, bias)`` in float32.

    Matches ``bn(x, use_running_average=True)`` identically:
    ``y = x * scale + bias`` with ``scale = gamma / sqrt(var + eps)`` and
    ``bias = beta - mean * scale``.
    """
    mean = bn.mean[...].astype(jnp.float32)
    var = bn.var[...].astype(jnp.float32)
    inv_std = jax.lax.rsqrt(var + bn.epsilon)
    scale = bn.scale[...].astype(jnp.float32) * inv_std if bn.scale is not None else inv_std
    bias = bn.bias[...].astype(jnp.float32) - mean * scale if bn.bias is not None else -mean * scale
    return scale, bias


def fold_conv_bn_inplace(conv: nnx.Conv, bn: nnx.BatchNorm) -> bool:
    """Fold eval-mode ``bn`` affine parameters into ``conv`` in float32 in place.

    Returns ``True`` when ``conv`` held plain floating-point array weights and was folded,
    or ``False`` if ``conv`` was already wrapped in a quantized container.
    """
    kernel_val = conv.kernel[...]
    if not isinstance(kernel_val, jax.Array) or not jnp.issubdtype(kernel_val.dtype, jnp.floating):
        return False
    if conv.bias is not None and not isinstance(conv.bias[...], jax.Array):
        return False

    scale_f32, bias_f32 = bn_eval_affine(bn)
    folded_kernel = kernel_val.astype(jnp.float32) * scale_f32[None, None, None, :]
    if conv.bias is not None:
        folded_bias = conv.bias[...].astype(jnp.float32) * scale_f32 + bias_f32
        conv.bias[...] = folded_bias
    else:
        folded_bias = bias_f32
        conv.bias = nnx.Param(folded_bias)
    conv.use_bias = True
    conv.kernel[...] = folded_kernel
    return True


def conv_bn_forward(
    conv: nnx.Conv,
    bn: nnx.BatchNorm | None,
    x: jax.Array,
    *,
    train: bool,
) -> jax.Array:
    """Apply ``conv`` followed by optional ``bn``, folding eval BatchNorm into conv weights.

    Only folds when ``not train`` and ``type(conv) is nnx.Conv`` so training statistics updates
    and Qwix-wrapped quantized convolutions execute through their standard paths.
    """
    if train or bn is None or not can_fuse_conv_weights(conv):
        y = conv(x)
        if bn is not None:
            y = bn(y, use_running_average=not train)
        return y

    x_typed = x.astype(conv.dtype) if conv.dtype is not None else x
    scale_f32, bias_f32 = bn_eval_affine(bn)
    kernel_f32 = unwrap_conv_kernel(conv).astype(jnp.float32) * scale_f32[None, None, None, :]
    if conv.bias is not None:
        folded_bias = conv.bias[...].astype(jnp.float32) * scale_f32 + bias_f32
    else:
        folded_bias = bias_f32

    padding: str | tuple[tuple[int, int], ...]
    if isinstance(conv.padding, str):
        padding = conv.padding
    elif isinstance(conv.padding, int):
        padding = ((conv.padding, conv.padding), (conv.padding, conv.padding))
    else:
        padding = tuple((p, p) if isinstance(p, int) else (p[0], p[1]) for p in conv.padding)
    strides: tuple[int, ...] = (
        (1, 1)
        if conv.strides is None
        else (conv.strides, conv.strides)
        if isinstance(conv.strides, int)
        else tuple(conv.strides)
    )
    rhs_dilation: tuple[int, ...] = (
        (1, 1)
        if conv.kernel_dilation is None
        else (conv.kernel_dilation, conv.kernel_dilation)
        if isinstance(conv.kernel_dilation, int)
        else tuple(conv.kernel_dilation)
    )
    y = jax.lax.conv_general_dilated(
        x_typed,
        kernel_f32.astype(x_typed.dtype),
        window_strides=strides,
        padding=padding,
        rhs_dilation=rhs_dilation,
        feature_group_count=conv.feature_group_count,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + folded_bias.astype(y.dtype)[None, None, None, :]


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
        x = conv_bn_forward(self.conv, self.bn, x, train=train)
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
        x = conv_bn_forward(self.atrous_conv, self.bn, x, train=train)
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
        if can_fuse_conv_weights(self.conv1):
            x_dtype = self.conv1.dtype if self.conv1.dtype is not None else x.dtype
            w_full = unwrap_conv_kernel(self.conv1).astype(jnp.float32)[0, 0]
            bias_out: jax.Array | None = (
                self.conv1.bias[...].astype(jnp.float32) if self.conv1.bias is not None else None
            )
            if not train and self.bn1 is not None:
                bn_s, bn_b = bn_eval_affine(self.bn1)
                w_full = w_full * bn_s[None, :]
                bias_out = bn_b if bias_out is None else bias_out * bn_s + bn_b

            w_typed = w_full.astype(x_dtype)
            branches = (self.aspp1, self.aspp2, self.aspp3, self.aspp4)
            inter_ch = w_typed.shape[0] // 5

            # Project 1x1 global average pooling branch once instead of upsampling 256 channels.
            x5 = self.global_avg_pool(x, train=train).astype(x_dtype)
            acc = jnp.dot(x5, w_typed[4 * inter_ch :])
            if bias_out is not None:
                acc = acc + bias_out.astype(x_dtype)[None, None, None, :]

            for idx, branch in enumerate(branches):
                h = branch(x, train=train).astype(x_dtype)
                acc = acc + jnp.dot(h, w_typed[idx * inter_ch : (idx + 1) * inter_ch])

            if train and self.bn1 is not None:
                acc = self.bn1(acc, use_running_average=False)
            acc = nnx.relu(acc)
            return self.dropout(acc, deterministic=not train)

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

    def forward_projected(
        self,
        x: jax.Array,
        *,
        padded_input: tuple[jax.Array, int, int],
        offset_modulator: tuple[jax.Array, jax.Array] | None = None,
        out_proj_kernel: jax.Array,
        train: bool = False,
    ) -> jax.Array:
        """Execute branch with shared padding and fused ``1x1`` output projection."""
        if not train:
            bn_scale, bn_bias = bn_eval_affine(self.bn) if self.bn is not None else (None, None)
            return self.atrous_conv.forward_fused(
                x,
                padded_input=padded_input,
                offset_modulator=offset_modulator,
                bn_scale=bn_scale,
                bn_bias=bn_bias,
                apply_relu=True,
                out_proj_kernel=out_proj_kernel,
            )

        h = self.atrous_conv.forward_fused(
            x,
            padded_input=padded_input,
            offset_modulator=offset_modulator,
            train=True,
        )
        if self.bn is not None:
            h = self.bn(h, use_running_average=False)
        h = nnx.relu(h)
        return jnp.dot(h.astype(out_proj_kernel.dtype), out_proj_kernel)

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        if (
            not train
            and self.bn is not None
            and can_fuse_conv_weights(self.atrous_conv.regular_conv)
        ):
            bn_scale, bn_bias = bn_eval_affine(self.bn)
            return self.atrous_conv.forward_fused(
                x,
                bn_scale=bn_scale,
                bn_bias=bn_bias,
                apply_relu=True,
            )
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
        if can_fuse_conv_weights(self.conv1):
            x_dtype = self.aspp1.atrous_conv.dtype
            x_typed = x.astype(x_dtype)
            branches = (self.aspp1, *self.aspp_deforms)
            num_branches = len(branches)

            w_full = unwrap_conv_kernel(self.conv1).astype(jnp.float32)[0, 0]
            bias_out: jax.Array | None = (
                self.conv1.bias[...].astype(jnp.float32) if self.conv1.bias is not None else None
            )
            if not train and self.bn1 is not None:
                bn_s, bn_b = bn_eval_affine(self.bn1)
                w_full = w_full * bn_s[None, :]
                bias_out = bn_b if bias_out is None else bias_out * bn_s + bn_b

            w_typed = w_full.astype(x_dtype)
            inter_ch = w_typed.shape[0] // (num_branches + 1)

            # Share a single 1-pixel zero-padded flattened input across all deformable branches.
            padded = prepare_deform_padded_input(x_typed)

            # Fuse all 1x1 deformable branches' offset+modulator projections into a single matmul.
            one_by_one_indices: list[int] = [
                idx
                for idx, br in enumerate(branches)
                if br.atrous_conv.kernel_size == (1, 1)
                and br.atrous_conv.stride == (1, 1)
                and br.atrous_conv.padding == (0, 0)
                and can_fuse_conv_weights(br.atrous_conv.offset_conv)
                and can_fuse_conv_weights(br.atrous_conv.modulator_conv)
                and br.atrous_conv.offset_conv.bias is not None
                and br.atrous_conv.modulator_conv.bias is not None
            ]
            precomputed_om: dict[int, tuple[jax.Array, jax.Array]] = {}
            if len(one_by_one_indices) >= 2:
                w_parts: list[jax.Array] = []
                b_parts: list[jax.Array] = []
                for idx in one_by_one_indices:
                    dc = branches[idx].atrous_conv
                    assert dc.offset_conv.bias is not None
                    assert dc.modulator_conv.bias is not None
                    w_parts.append(unwrap_conv_kernel(dc.offset_conv).astype(x_dtype)[0, 0])
                    w_parts.append(unwrap_conv_kernel(dc.modulator_conv).astype(x_dtype)[0, 0])
                    b_parts.append(dc.offset_conv.bias[...].astype(x_dtype))
                    b_parts.append(dc.modulator_conv.bias[...].astype(x_dtype))
                w_cat = jnp.concatenate(w_parts, axis=-1)
                b_cat = jnp.concatenate(b_parts, axis=-1)
                om_all = jnp.dot(x_typed, w_cat) + b_cat
                two = jnp.asarray(2.0, dtype=x_dtype)
                cursor = 0
                for idx in one_by_one_indices:
                    off_i = om_all[..., cursor : cursor + 2]
                    mod_i = two * jax.nn.sigmoid(om_all[..., cursor + 2 : cursor + 3])
                    precomputed_om[idx] = (off_i, mod_i)
                    cursor += 3

            # Project 1x1 global average pooling once instead of upsampling inter_ch channels.
            x5 = self.global_avg_pool(x_typed, train=train).astype(x_dtype)
            acc = jnp.dot(x5, w_typed[num_branches * inter_ch :])
            if bias_out is not None:
                acc = acc + bias_out.astype(x_dtype)[None, None, None, :]

            for idx, branch in enumerate(branches):
                w_slice = w_typed[idx * inter_ch : (idx + 1) * inter_ch]
                acc = acc + branch.forward_projected(
                    x_typed,
                    padded_input=padded,
                    offset_modulator=precomputed_om.get(idx),
                    out_proj_kernel=w_slice,
                    train=train,
                )

            if train and self.bn1 is not None:
                acc = self.bn1(acc, use_running_average=False)
            acc = nnx.relu(acc)
            return self.dropout(acc, deterministic=not train)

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
