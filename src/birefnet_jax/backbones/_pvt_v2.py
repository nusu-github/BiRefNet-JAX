"""Pyramid Vision Transformer v2 (PVT v2) backbone implemented in Flax NNX (NHWC).

Supports the four BiRefNet v1 presets: ``pvt_v2_b0``, ``pvt_v2_b1``, ``pvt_v2_b2``,
and ``pvt_v2_b5``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from birefnet_jax.backbones._swin import DropPath
from birefnet_jax.types import Precision

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)
# Cap PVTv2 spatial-reduction attention FP32 softmax matrix per query chunk to 64 MiB so
# 2048x2048 Stage-0 (262,144 queries x 4,096 keys = 4.0 GiB) runs in <=64 MiB (J-DOCUMENTED-MAGIC).
_MAX_SR_ATTN_BYTES: int = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PVTv2Config:
    """Configuration for :class:`PVTv2`.

    Attributes:
        in_channels: Number of input image channels.
        embed_dims: Channel width of each of the 4 stages.
        num_heads: Number of attention heads per stage.
        mlp_ratios: Feed-forward hidden expansion ratio per stage.
        depths: Number of transformer blocks per stage.
        sr_ratios: Spatial reduction ratios for attention keys/values per stage.
        qkv_bias: Whether to include biases in query and key-value projections.
        qk_scale: Optional override for ``head_dim ** -0.5`` attention scaling.
        drop_rate: Dropout rate in attention projection and MLP.
        attn_drop_rate: Dropout rate on attention weights.
        drop_path_rate: Maximum stochastic depth drop rate across blocks.
        block_norm_eps: Epsilon for block and stage LayerNorms (upstream ``1e-6``).
        embed_norm_eps: Epsilon for OverlapPatchEmbed and SR LayerNorms (upstream ``1e-5``).
        precision: Compute precision for activations and matrix multiplications.
        remat: Whether to apply per-block activation checkpointing during training.
    """

    in_channels: int = 3
    embed_dims: tuple[int, int, int, int] = (64, 128, 320, 512)
    num_heads: tuple[int, int, int, int] = (1, 2, 5, 8)
    mlp_ratios: tuple[float, float, float, float] = (8.0, 8.0, 4.0, 4.0)
    depths: tuple[int, int, int, int] = (3, 4, 6, 3)
    sr_ratios: tuple[int, int, int, int] = (8, 4, 2, 1)
    qkv_bias: bool = True
    qk_scale: float | None = None
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    block_norm_eps: float = 1e-6
    embed_norm_eps: float = 1e-5
    precision: Precision = Precision.FLOAT32
    remat: bool = False

    def __post_init__(self) -> None:
        for dim, heads in zip(self.embed_dims, self.num_heads, strict=True):
            if dim <= 0 or heads <= 0 or dim % heads != 0:
                msg = f"embed_dim ({dim}) must be positive and divisible by num_heads ({heads})."
                raise ValueError(msg)

    @property
    def out_channels(self) -> tuple[int, int, int, int]:
        """Channel widths of the 4 stage outputs."""
        return self.embed_dims


def pvt_v2_b0(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> PVTv2Config:
    """Create the PVT v2 B0 backbone configuration."""
    return PVTv2Config(
        embed_dims=(32, 64, 160, 256),
        num_heads=(1, 2, 5, 8),
        mlp_ratios=(8.0, 8.0, 4.0, 4.0),
        depths=(2, 2, 2, 2),
        sr_ratios=(8, 4, 2, 1),
        precision=precision,
        remat=remat,
    )


def pvt_v2_b1(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> PVTv2Config:
    """Create the PVT v2 B1 backbone configuration."""
    return PVTv2Config(
        embed_dims=(64, 128, 320, 512),
        num_heads=(1, 2, 5, 8),
        mlp_ratios=(8.0, 8.0, 4.0, 4.0),
        depths=(2, 2, 2, 2),
        sr_ratios=(8, 4, 2, 1),
        precision=precision,
        remat=remat,
    )


def pvt_v2_b2(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> PVTv2Config:
    """Create the PVT v2 B2 backbone configuration."""
    return PVTv2Config(
        embed_dims=(64, 128, 320, 512),
        num_heads=(1, 2, 5, 8),
        mlp_ratios=(8.0, 8.0, 4.0, 4.0),
        depths=(3, 4, 6, 3),
        sr_ratios=(8, 4, 2, 1),
        precision=precision,
        remat=remat,
    )


def pvt_v2_b5(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> PVTv2Config:
    """Create the PVT v2 B5 backbone configuration."""
    return PVTv2Config(
        embed_dims=(64, 128, 320, 512),
        num_heads=(1, 2, 5, 8),
        mlp_ratios=(4.0, 4.0, 4.0, 4.0),
        depths=(3, 6, 40, 3),
        sr_ratios=(8, 4, 2, 1),
        precision=precision,
        remat=remat,
    )


class _DWConv(nnx.Module):
    """3x3 depthwise convolution operating on flattened spatial tokens."""

    def __init__(
        self,
        dim: int,
        *,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.dwconv = nnx.Conv(
            in_features=dim,
            out_features=dim,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            feature_group_count=dim,
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, h: int, w: int) -> jax.Array:
        b, _, c = x.shape
        x_2d = x.reshape(b, h, w, c)
        x_2d = self.dwconv(x_2d)
        return x_2d.reshape(b, h * w, c)


class _PVTMlp(nnx.Module):
    """PVT v2 convolutional MLP: Linear -> 3x3 DWConv -> GELU -> Linear."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        *,
        drop: float = 0.0,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        out_dim = out_features if out_features is not None else in_features
        self.fc1 = nnx.Linear(in_features, hidden_features, dtype=dtype, rngs=rngs)
        self.dwconv = _DWConv(hidden_features, dtype=dtype, rngs=rngs)
        self.fc2 = nnx.Linear(hidden_features, out_dim, dtype=dtype, rngs=rngs)
        self.drop = nnx.Dropout(rate=drop, rngs=rngs)

    def __call__(self, x: jax.Array, h: int, w: int, *, train: bool = False) -> jax.Array:
        x = self.fc1(x)
        x = self.dwconv(x, h, w)
        x = jax.nn.gelu(x, approximate=False)
        x = self.drop(x, deterministic=not train)
        x = self.fc2(x)
        x = self.drop(x, deterministic=not train)
        return x


class _SpatialReductionAttention(nnx.Module):
    """Multi-head self-attention with optional strided convolutional spatial reduction."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        sr_ratio: int = 1,
        sr_norm_eps: float = 1e-5,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = float(qk_scale) if qk_scale is not None else float(head_dim**-0.5)
        self.sr_ratio = sr_ratio

        self.q = nnx.Linear(dim, dim, use_bias=qkv_bias, dtype=dtype, rngs=rngs)
        self.kv = nnx.Linear(dim, dim * 2, use_bias=qkv_bias, dtype=dtype, rngs=rngs)
        self.attn_drop = nnx.Dropout(rate=attn_drop, rngs=rngs)
        self.proj = nnx.Linear(dim, dim, use_bias=True, dtype=dtype, rngs=rngs)
        self.proj_drop = nnx.Dropout(rate=proj_drop, rngs=rngs)

        if sr_ratio > 1:
            self.sr: nnx.Conv | None = nnx.Conv(
                in_features=dim,
                out_features=dim,
                kernel_size=(sr_ratio, sr_ratio),
                strides=(sr_ratio, sr_ratio),
                padding="VALID",
                use_bias=True,
                dtype=dtype,
                rngs=rngs,
            )
            self.norm: nnx.LayerNorm | None = nnx.LayerNorm(
                dim, epsilon=sr_norm_eps, dtype=dtype, rngs=rngs
            )
        else:
            self.sr = None
            self.norm = None

    def __call__(self, x: jax.Array, h: int, w: int, *, train: bool = False) -> jax.Array:
        b, n, c = x.shape
        head_dim = c // self.num_heads
        q = self.q(x).reshape(b, n, self.num_heads, head_dim)
        q = jnp.transpose(q, (0, 2, 1, 3))  # (B, H, N, Dh)

        if self.sr is not None and self.norm is not None:
            x_sr = self.sr(x.reshape(b, h, w, c))
            x_sr = x_sr.reshape(b, -1, c)
            x_sr = self.norm(x_sr)
            kv = self.kv(x_sr).reshape(b, -1, 2, self.num_heads, head_dim)
        else:
            kv = self.kv(x).reshape(b, -1, 2, self.num_heads, head_dim)

        kv = jnp.transpose(kv, (2, 0, 3, 1, 4))  # (2, B, H, M, Dh)
        k, v = kv[0], kv[1]
        m = k.shape[2]
        q_scaled = q * jnp.asarray(self.scale, dtype=q.dtype)

        attn_bytes = b * self.num_heads * n * m * 4
        can_chunk = (not train) or (self.attn_drop.rate == 0.0)
        if can_chunk and attn_bytes > _MAX_SR_ATTN_BYTES:
            bytes_per_q = max(1, b * self.num_heads * m * 4)
            raw_chunk = max(1, min(n, _MAX_SR_ATTN_BYTES // bytes_per_q))
            chunk_q = max(64, (raw_chunk // 64) * 64) if raw_chunk >= 64 else raw_chunk
            if chunk_q < n:
                num_chunks = (n + chunk_q - 1) // chunk_q
                padded_n = num_chunks * chunk_q
                q_pad = (
                    jnp.pad(q_scaled, ((0, 0), (0, 0), (0, padded_n - n), (0, 0)))
                    if padded_n > n
                    else q_scaled
                )
                q_chunks = jnp.transpose(
                    q_pad.reshape(b, self.num_heads, num_chunks, chunk_q, head_dim),
                    (2, 0, 1, 3, 4),
                )

                def _query_chunk(qc: jax.Array) -> jax.Array:
                    attn_c = jnp.einsum("bhid,bhjd->bhij", qc, k)
                    attn_c = jax.nn.softmax(attn_c.astype(jnp.float32), axis=-1).astype(q.dtype)
                    return jnp.einsum("bhij,bhjd->bhid", attn_c, v)

                step_fn = jax.checkpoint(_query_chunk) if train else _query_chunk
                out_chunks = jax.lax.map(step_fn, q_chunks)
                out = jnp.transpose(out_chunks, (1, 0, 3, 2, 4)).reshape(b, padded_n, c)[:, :n, :]
                out = self.proj(out)
                return self.proj_drop(out, deterministic=not train)

        attn = jnp.einsum("bhid,bhjd->bhij", q_scaled, k)
        attn = jax.nn.softmax(attn.astype(jnp.float32), axis=-1).astype(q.dtype)
        attn = self.attn_drop(attn, deterministic=not train)

        out = jnp.einsum("bhij,bhjd->bhid", attn, v)
        out = jnp.transpose(out, (0, 2, 1, 3)).reshape(b, n, c)
        out = self.proj(out)
        out = self.proj_drop(out, deterministic=not train)
        return out


class _PVTBlock(nnx.Module):
    """Single PVT v2 transformer block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        sr_ratio: int = 1,
        block_norm_eps: float = 1e-6,
        sr_norm_eps: float = 1e-5,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.norm1 = nnx.LayerNorm(dim, epsilon=block_norm_eps, dtype=dtype, rngs=rngs)
        self.attn = _SpatialReductionAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            sr_ratio=sr_ratio,
            sr_norm_eps=sr_norm_eps,
            dtype=dtype,
            rngs=rngs,
        )
        self.drop_path = DropPath(rate=drop_path, rngs=rngs)
        self.norm2 = nnx.LayerNorm(dim, epsilon=block_norm_eps, dtype=dtype, rngs=rngs)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = _PVTMlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            drop=drop,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, h: int, w: int, *, train: bool = False) -> jax.Array:
        x = x + self.drop_path(self.attn(self.norm1(x), h, w, train=train), deterministic=not train)
        x = x + self.drop_path(self.mlp(self.norm2(x), h, w, train=train), deterministic=not train)
        return x


@nnx.remat(static_argnums=(2, 3, 4))
def _run_pvt_block_remat(
    blk: _PVTBlock,
    x: jax.Array,
    h: int,
    w: int,
    train: bool,
) -> jax.Array:
    return blk(x, h, w, train=train)


class _OverlapPatchEmbed(nnx.Module):
    """Overlapping convolutional patch embedding followed by LayerNorm."""

    def __init__(
        self,
        patch_size: int,
        stride: int,
        in_channels: int,
        embed_dim: int,
        *,
        norm_eps: float = 1e-5,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        pad = patch_size // 2
        self.proj = nnx.Conv(
            in_features=in_channels,
            out_features=embed_dim,
            kernel_size=(patch_size, patch_size),
            strides=(stride, stride),
            padding=((pad, pad), (pad, pad)),
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.norm = nnx.LayerNorm(embed_dim, epsilon=norm_eps, dtype=dtype, rngs=rngs)

    def __call__(self, x: jax.Array) -> tuple[jax.Array, int, int]:
        """Embed NHWC ``(B, H, W, C)`` into flattened tokens ``(B, H'*W', embed_dim)``."""
        x = self.proj(x)
        b, h, w, c = x.shape
        x = x.reshape(b, h * w, c)
        x = self.norm(x)
        return x, h, w


class PVTv2(nnx.Module):
    """Pyramid Vision Transformer v2 hierarchical vision backbone (NHWC).

    Args:
        config: Frozen :class:`PVTv2Config` specifying stage widths, depths, and options.
        rngs: NNX RNG collection for parameter and dropout initialization.
    """

    def __init__(self, config: PVTv2Config, *, rngs: nnx.Rngs) -> None:
        self.config = config
        dtype = config.precision.to_dtype()

        patch_specs = (
            (7, 4, config.in_channels, config.embed_dims[0]),
            (3, 2, config.embed_dims[0], config.embed_dims[1]),
            (3, 2, config.embed_dims[1], config.embed_dims[2]),
            (3, 2, config.embed_dims[2], config.embed_dims[3]),
        )
        self.patch_embeds = nnx.List(
            [
                _OverlapPatchEmbed(
                    patch_size=ps,
                    stride=st,
                    in_channels=ic,
                    embed_dim=oc,
                    norm_eps=config.embed_norm_eps,
                    dtype=dtype,
                    rngs=rngs,
                )
                for ps, st, ic, oc in patch_specs
            ]
        )

        dpr = np.linspace(0.0, config.drop_path_rate, sum(config.depths)).tolist()
        stages: list[nnx.List[_PVTBlock]] = []
        cursor = 0
        for stage_idx in range(4):
            depth = config.depths[stage_idx]
            stage_blocks = nnx.List(
                [
                    _PVTBlock(
                        dim=config.embed_dims[stage_idx],
                        num_heads=config.num_heads[stage_idx],
                        mlp_ratio=config.mlp_ratios[stage_idx],
                        qkv_bias=config.qkv_bias,
                        qk_scale=config.qk_scale,
                        drop=config.drop_rate,
                        attn_drop=config.attn_drop_rate,
                        drop_path=dpr[cursor + i],
                        sr_ratio=config.sr_ratios[stage_idx],
                        block_norm_eps=config.block_norm_eps,
                        sr_norm_eps=config.embed_norm_eps,
                        dtype=dtype,
                        rngs=rngs,
                    )
                    for i in range(depth)
                ]
            )
            stages.append(stage_blocks)
            cursor += depth
        self.blocks = nnx.List(stages)

        self.norms = nnx.List(
            [
                nnx.LayerNorm(dim, epsilon=config.block_norm_eps, dtype=dtype, rngs=rngs)
                for dim in config.embed_dims
            ]
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> tuple[jax.Array, ...]:
        """Extract 4 multi-scale NHWC feature maps at strides ``4, 8, 16, 32``.

        Args:
            x: Input image tensor of shape ``(B, H, W, C)``.
            train: Enables dropout and stochastic depth when ``True``.

        Returns:
            4-tuple ``(x1, x2, x3, x4)`` of NHWC feature maps.
        """
        dtype = self.config.precision.to_dtype()
        x = x.astype(dtype)
        b = x.shape[0]
        outs: list[jax.Array] = []

        for stage_idx in range(4):
            x, h, w = self.patch_embeds[stage_idx](x)
            for blk in self.blocks[stage_idx]:
                if self.config.remat and train:
                    x = _run_pvt_block_remat(blk, x, h, w, train)
                else:
                    x = blk(x, h, w, train=train)
            x = self.norms[stage_idx](x)
            x = x.reshape(b, h, w, self.config.embed_dims[stage_idx])
            outs.append(x)

        return tuple(outs)
