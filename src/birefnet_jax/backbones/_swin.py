"""Swin Transformer v1 vision backbone implemented in Flax NNX (NHWC layout).

Follows the hierarchical shifted-window architecture used in BiRefNet v1
(``swin_v1_t``, ``swin_v1_s``, ``swin_v1_b``, ``swin_v1_l``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from birefnet_jax.types import Precision

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)


@dataclass(frozen=True, slots=True)
class SwinConfig:
    """Configuration for :class:`SwinTransformer`.

    Attributes:
        patch_size: Non-overlapping patch size applied to input images.
        in_channels: Number of input image channels.
        embed_dim: Base channel width at stage 0; doubles after each merge.
        depths: Number of transformer blocks in each stage.
        num_heads: Number of attention heads in each stage.
        window_size: Local attention window height and width.
        mlp_ratio: Ratio of MLP hidden dimension to stage channel dimension.
        qkv_bias: Whether to include learnable biases in QKV projections.
        qk_scale: Optional override for ``head_dim ** -0.5`` attention scaling.
        drop_rate: Dropout rate after patch embedding, attention projection, and MLP.
        attn_drop_rate: Dropout rate on attention probabilities.
        drop_path_rate: Maximum stochastic depth drop rate across blocks.
        patch_norm: Whether to apply LayerNorm after patch projection.
        out_indices: Stage indices whose normalized feature maps are returned.
        layer_norm_eps: Epsilon for LayerNorm (matches PyTorch default ``1e-5``).
        precision: Compute precision for activations and matrix multiplications.
        remat: Whether to apply per-block activation checkpointing during training.
    """

    patch_size: int = 4
    in_channels: int = 3
    embed_dim: int = 96
    depths: tuple[int, ...] = (2, 2, 6, 2)
    num_heads: tuple[int, ...] = (3, 6, 12, 24)
    window_size: int = 7
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    qk_scale: float | None = None
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.2
    patch_norm: bool = True
    out_indices: tuple[int, ...] = (0, 1, 2, 3)
    layer_norm_eps: float = 1e-5
    precision: Precision = Precision.FLOAT32
    remat: bool = False

    def __post_init__(self) -> None:
        if len(self.depths) != len(self.num_heads):
            msg = (
                f"depths length ({len(self.depths)}) must match "
                f"num_heads length ({len(self.num_heads)})."
            )
            raise ValueError(msg)
        if self.patch_size <= 0 or self.window_size <= 0 or self.embed_dim <= 0:
            msg = "patch_size, window_size, and embed_dim must be positive."
            raise ValueError(msg)

    @property
    def out_channels(self) -> tuple[int, ...]:
        """Channel widths for the configured ``out_indices`` stages."""
        return tuple(self.embed_dim * (2**i) for i in self.out_indices)


def swin_v1_t(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> SwinConfig:
    """Create the Swin-Tiny (window size 7) backbone configuration."""
    return SwinConfig(
        embed_dim=96,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        precision=precision,
        remat=remat,
    )


def swin_v1_s(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> SwinConfig:
    """Create the Swin-Small (window size 7) backbone configuration."""
    return SwinConfig(
        embed_dim=96,
        depths=(2, 2, 18, 2),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        precision=precision,
        remat=remat,
    )


def swin_v1_b(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> SwinConfig:
    """Create the Swin-Base (window size 12) backbone configuration."""
    return SwinConfig(
        embed_dim=128,
        depths=(2, 2, 18, 2),
        num_heads=(4, 8, 16, 32),
        window_size=12,
        precision=precision,
        remat=remat,
    )


def swin_v1_l(
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
) -> SwinConfig:
    """Create the Swin-Large (window size 12) backbone configuration."""
    return SwinConfig(
        embed_dim=192,
        depths=(2, 2, 18, 2),
        num_heads=(6, 12, 24, 48),
        window_size=12,
        precision=precision,
        remat=remat,
    )


class DropPath(nnx.Module):
    """Per-sample stochastic depth regularization.

    Args:
        rate: Probability of dropping a residual branch during training.
        rngs: NNX RNG collection providing the ``dropout`` (or ``params``) stream.
    """

    def __init__(self, rate: float = 0.0, *, rngs: nnx.Rngs | None = None) -> None:
        self.rate = float(rate)
        self.rngs = rngs

    def __call__(
        self,
        x: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        if deterministic or self.rate <= 0.0:
            return x
        if self.rate >= 1.0:
            return jnp.zeros_like(x)
        active_rngs = rngs if rngs is not None else self.rngs
        if active_rngs is None:
            msg = "DropPath requires rngs when deterministic=False and rate > 0."
            raise ValueError(msg)
        key = active_rngs.dropout() if "dropout" in active_rngs else active_rngs()
        keep_prob = 1.0 - self.rate
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = jax.random.bernoulli(key, p=keep_prob, shape=shape)
        return jnp.where(mask, x / jnp.asarray(keep_prob, dtype=x.dtype), jnp.zeros_like(x))


def _window_partition(x: jax.Array, window_size: int) -> jax.Array:
    """Partition ``(B, H, W, C)`` into ``(B * nW, window_size, window_size, C)``."""
    b, h, w, c = x.shape
    x = x.reshape(b, h // window_size, window_size, w // window_size, window_size, c)
    return jnp.transpose(x, (0, 1, 3, 2, 4, 5)).reshape(-1, window_size, window_size, c)


def _window_reverse(windows: jax.Array, window_size: int, h: int, w: int) -> jax.Array:
    """Reverse :func:`_window_partition` back to ``(B, H, W, C)``."""
    c = windows.shape[-1]
    n_h = h // window_size
    n_w = w // window_size
    b = windows.shape[0] // (n_h * n_w)
    x = windows.reshape(b, n_h, n_w, window_size, window_size, c)
    return jnp.transpose(x, (0, 1, 3, 2, 4, 5)).reshape(b, h, w, c)


@lru_cache(maxsize=16)
def _relative_position_index_np(wh: int, ww: int) -> np.ndarray:
    """Compute pairwise relative position indices of shape ``(Wh*Ww, Wh*Ww)``."""
    coords_h = np.arange(wh, dtype=np.int32)
    coords_w = np.arange(ww, dtype=np.int32)
    grid_h, grid_w = np.meshgrid(coords_h, coords_w, indexing="ij")
    coords_flat = np.stack([grid_h.reshape(-1), grid_w.reshape(-1)], axis=0)  # (2, N)
    rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, N, N)
    rel_coords = np.transpose(rel_coords, (1, 2, 0))  # (N, N, 2)
    rel_coords[:, :, 0] += wh - 1
    rel_coords[:, :, 1] += ww - 1
    rel_coords[:, :, 0] *= 2 * ww - 1
    return rel_coords.sum(axis=-1).astype(np.int32)


@lru_cache(maxsize=64)
def _shifted_window_mask_np(hp: int, wp: int, window_size: int, shift_size: int) -> np.ndarray:
    """Compute boolean shifted-window mask ``(nW, N, N)`` where True marks valid pairs."""
    img_mask = np.zeros((1, hp, wp, 1), dtype=np.int32)
    h_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )
    w_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )
    cnt = 0
    for hs in h_slices:
        for ws in w_slices:
            img_mask[:, hs, ws, :] = cnt
            cnt += 1

    n_h = hp // window_size
    n_w = wp // window_size
    mask_windows = (
        img_mask.reshape(1, n_h, window_size, n_w, window_size, 1)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(n_h * n_w, window_size * window_size)
    )
    return (mask_windows[:, None, :] - mask_windows[:, :, None]) == 0


class _SwinMlp(nnx.Module):
    """Two-layer feed-forward network with exact GELU activation."""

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
        self.fc2 = nnx.Linear(hidden_features, out_dim, dtype=dtype, rngs=rngs)
        self.drop = nnx.Dropout(rate=drop, rngs=rngs)

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x = self.fc1(x)
        x = jax.nn.gelu(x, approximate=False)
        x = self.drop(x, deterministic=not train)
        x = self.fc2(x)
        x = self.drop(x, deterministic=not train)
        return x


class _WindowAttention(nnx.Module):
    """Windowed multi-head self-attention with learnable relative position bias."""

    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int],
        num_heads: int,
        *,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = float(qk_scale) if qk_scale is not None else float(head_dim**-0.5)
        self.dtype = dtype

        table_len = (2 * window_size[0] - 1) * (2 * window_size[1] - 1)
        init = nnx.initializers.truncated_normal(stddev=0.02)
        self.relative_position_bias_table = nnx.Param(
            init(rngs.params(), (table_len, num_heads), jnp.float32)
        )
        self.qkv = nnx.Linear(dim, dim * 3, use_bias=qkv_bias, dtype=dtype, rngs=rngs)
        self.attn_drop = nnx.Dropout(rate=attn_drop, rngs=rngs)
        self.proj = nnx.Linear(dim, dim, use_bias=True, dtype=dtype, rngs=rngs)
        self.proj_drop = nnx.Dropout(rate=proj_drop, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        mask: jax.Array | None = None,
        *,
        train: bool = False,
    ) -> jax.Array:
        """Compute window self-attention.

        Args:
            x: Window tokens of shape ``(B * nW, Wh * Ww, C)``.
            mask: Optional boolean validity mask of shape ``(nW, N, N)`` where
                ``True`` permits attention and ``False`` masks it out.
            train: Enables dropout when ``True``.
        """
        b_win, n, c = x.shape
        head_dim = c // self.num_heads

        qkv = self.qkv(x).reshape(b_win, n, 3, self.num_heads, head_dim)
        qkv = jnp.transpose(qkv, (2, 0, 3, 1, 4))  # (3, B_, H, N, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * jnp.asarray(self.scale, dtype=q.dtype)
        attn = jnp.einsum("bhid,bhjd->bhij", q, k)

        rel_idx = jnp.asarray(_relative_position_index_np(*self.window_size))
        rel_bias = self.relative_position_bias_table[...][rel_idx.reshape(-1)].reshape(
            n, n, self.num_heads
        )
        rel_bias = jnp.transpose(rel_bias, (2, 0, 1))[None, :, :, :].astype(attn.dtype)
        attn = attn + rel_bias

        if mask is not None:
            nw = mask.shape[0]
            attn_4d = attn.reshape(b_win // nw, nw, self.num_heads, n, n)
            neg_val = jnp.asarray(jnp.finfo(attn.dtype).min, dtype=attn.dtype)
            attn_4d = jnp.where(mask[None, :, None, :, :], attn_4d, neg_val)
            attn = attn_4d.reshape(b_win, self.num_heads, n, n)

        attn = jax.nn.softmax(attn.astype(jnp.float32), axis=-1).astype(q.dtype)
        attn = self.attn_drop(attn, deterministic=not train)

        out = jnp.einsum("bhij,bhjd->bhid", attn, v)
        out = jnp.transpose(out, (0, 2, 1, 3)).reshape(b_win, n, c)
        out = self.proj(out)
        out = self.proj_drop(out, deterministic=not train)
        return out


class _SwinTransformerBlock(nnx.Module):
    """Single Swin Transformer block (W-MSA or SW-MSA + MLP)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        layer_norm_eps: float = 1e-5,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        if not (0 <= shift_size < window_size):
            msg = (
                f"shift_size ({shift_size}) must satisfy "
                f"0 <= shift_size < window_size ({window_size})."
            )
            raise ValueError(msg)
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nnx.LayerNorm(dim, epsilon=layer_norm_eps, dtype=dtype, rngs=rngs)
        self.attn = _WindowAttention(
            dim=dim,
            window_size=(window_size, window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            dtype=dtype,
            rngs=rngs,
        )
        self.drop_path = DropPath(rate=drop_path, rngs=rngs)
        self.norm2 = nnx.LayerNorm(dim, epsilon=layer_norm_eps, dtype=dtype, rngs=rngs)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = _SwinMlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            drop=drop,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        h: int,
        w: int,
        attn_mask: jax.Array | None,
        *,
        train: bool = False,
    ) -> jax.Array:
        """Apply Swin Transformer block to flattened tokens ``(B, H * W, C)``."""
        b, _, c = x.shape
        shortcut = x
        x = self.norm1(x).reshape(b, h, w, c)

        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        if pad_r > 0 or pad_b > 0:
            x = jnp.pad(x, ((0, 0), (0, pad_b), (0, pad_r), (0, 0)))
        hp, wp = h + pad_b, w + pad_r

        if self.shift_size > 0:
            shifted_x = jnp.roll(x, shift=(-self.shift_size, -self.shift_size), axis=(1, 2))
            mask = attn_mask
        else:
            shifted_x = x
            mask = None

        x_windows = _window_partition(shifted_x, self.window_size)
        x_windows = x_windows.reshape(-1, self.window_size * self.window_size, c)

        attn_windows = self.attn(x_windows, mask=mask, train=train)
        attn_windows = attn_windows.reshape(-1, self.window_size, self.window_size, c)
        shifted_x = _window_reverse(attn_windows, self.window_size, hp, wp)

        if self.shift_size > 0:
            x = jnp.roll(shifted_x, shift=(self.shift_size, self.shift_size), axis=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :h, :w, :]

        x = x.reshape(b, h * w, c)
        x = shortcut + self.drop_path(x, deterministic=not train)
        x = x + self.drop_path(self.mlp(self.norm2(x), train=train), deterministic=not train)
        return x


@nnx.remat(static_argnums=(2, 3, 5))
def _run_swin_block_remat(
    blk: _SwinTransformerBlock,
    x: jax.Array,
    h: int,
    w: int,
    attn_mask: jax.Array | None,
    train: bool,
) -> jax.Array:
    return blk(x, h, w, attn_mask, train=train)


class _PatchMerging(nnx.Module):
    """Spatial 2x downsampling via 4-quadrant concatenation + LayerNorm + Linear."""

    def __init__(
        self,
        dim: int,
        *,
        layer_norm_eps: float = 1e-5,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.dim = dim
        self.norm = nnx.LayerNorm(4 * dim, epsilon=layer_norm_eps, dtype=dtype, rngs=rngs)
        self.reduction = nnx.Linear(4 * dim, 2 * dim, use_bias=False, dtype=dtype, rngs=rngs)

    def __call__(self, x: jax.Array, h: int, w: int) -> jax.Array:
        b, _, c = x.shape
        x = x.reshape(b, h, w, c)
        pad_b = h % 2
        pad_r = w % 2
        if pad_b or pad_r:
            x = jnp.pad(x, ((0, 0), (0, pad_b), (0, pad_r), (0, 0)))

        # Exact upstream 4-quadrant concatenation order:
        # (even H, even W), (odd H, even W), (even H, odd W), (odd H, odd W).
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = jnp.concatenate([x0, x1, x2, x3], axis=-1)
        x = x.reshape(b, -1, 4 * c)
        x = self.norm(x)
        return self.reduction(x)


class _BasicLayer(nnx.Module):
    """Single stage of :class:`SwinTransformer` with optional downsampling."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        *,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: list[float],
        downsample: bool = True,
        layer_norm_eps: float = 1e-5,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        remat: bool = False,
        rngs: nnx.Rngs,
    ) -> None:
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.remat = remat
        self.blocks = nnx.List(
            [
                _SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i],
                    layer_norm_eps=layer_norm_eps,
                    dtype=dtype,
                    rngs=rngs,
                )
                for i in range(depth)
            ]
        )
        self.downsample: _PatchMerging | None = (
            _PatchMerging(dim=dim, layer_norm_eps=layer_norm_eps, dtype=dtype, rngs=rngs)
            if downsample
            else None
        )

    def __call__(
        self,
        x: jax.Array,
        h: int,
        w: int,
        *,
        train: bool = False,
    ) -> tuple[jax.Array, int, int, jax.Array, int, int]:
        hp = ((h + self.window_size - 1) // self.window_size) * self.window_size
        wp = ((w + self.window_size - 1) // self.window_size) * self.window_size
        attn_mask = jnp.asarray(_shifted_window_mask_np(hp, wp, self.window_size, self.shift_size))

        for blk in self.blocks:
            if self.remat and train:
                x = _run_swin_block_remat(blk, x, h, w, attn_mask, train)
            else:
                x = blk(x, h, w, attn_mask, train=train)

        if self.downsample is not None:
            x_down = self.downsample(x, h, w)
            wh, ww = (h + 1) // 2, (w + 1) // 2
            return x, h, w, x_down, wh, ww
        return x, h, w, x, h, w


class _PatchEmbed(nnx.Module):
    """Image-to-patch embedding using a strided convolution and optional LayerNorm."""

    def __init__(
        self,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 96,
        *,
        patch_norm: bool = True,
        layer_norm_eps: float = 1e-5,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.patch_size = (patch_size, patch_size)
        self.embed_dim = embed_dim
        self.proj = nnx.Conv(
            in_features=in_channels,
            out_features=embed_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            padding="VALID",
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.norm: nnx.LayerNorm | None = (
            nnx.LayerNorm(embed_dim, epsilon=layer_norm_eps, dtype=dtype, rngs=rngs)
            if patch_norm
            else None
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Project ``(B, H, W, C)`` to ``(B, ceil(H/P), ceil(W/P), embed_dim)``."""
        _, h, w, _ = x.shape
        ph, pw = self.patch_size
        pad_b = (ph - h % ph) % ph
        pad_r = (pw - w % pw) % pw
        if pad_b > 0 or pad_r > 0:
            x = jnp.pad(x, ((0, 0), (0, pad_b), (0, pad_r), (0, 0)))
        x = self.proj(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


class SwinTransformer(nnx.Module):
    """Hierarchical Swin Transformer v1 vision backbone (NHWC).

    Args:
        config: Frozen :class:`SwinConfig` specifying architecture and compute options.
        rngs: NNX RNG collection for parameter and dropout initialization.
    """

    def __init__(self, config: SwinConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        dtype = config.precision.to_dtype()
        self.num_layers = len(config.depths)
        self.num_features = tuple(config.embed_dim * (2**i) for i in range(self.num_layers))

        self.patch_embed = _PatchEmbed(
            patch_size=config.patch_size,
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
            patch_norm=config.patch_norm,
            layer_norm_eps=config.layer_norm_eps,
            dtype=dtype,
            rngs=rngs,
        )
        self.pos_drop = nnx.Dropout(rate=config.drop_rate, rngs=rngs)

        total_depth = sum(config.depths)
        dpr = np.linspace(0.0, config.drop_path_rate, total_depth).tolist()

        layers: list[_BasicLayer] = []
        cursor = 0
        for i_layer in range(self.num_layers):
            depth = config.depths[i_layer]
            layers.append(
                _BasicLayer(
                    dim=self.num_features[i_layer],
                    depth=depth,
                    num_heads=config.num_heads[i_layer],
                    window_size=config.window_size,
                    mlp_ratio=config.mlp_ratio,
                    qkv_bias=config.qkv_bias,
                    qk_scale=config.qk_scale,
                    drop=config.drop_rate,
                    attn_drop=config.attn_drop_rate,
                    drop_path=dpr[cursor : cursor + depth],
                    downsample=i_layer < self.num_layers - 1,
                    layer_norm_eps=config.layer_norm_eps,
                    dtype=dtype,
                    remat=config.remat,
                    rngs=rngs,
                )
            )
            cursor += depth
        self.layers = nnx.List(layers)

        norms: list[nnx.LayerNorm | None] = []
        for i_layer in range(self.num_layers):
            if i_layer in config.out_indices:
                norms.append(
                    nnx.LayerNorm(
                        self.num_features[i_layer],
                        epsilon=config.layer_norm_eps,
                        dtype=dtype,
                        rngs=rngs,
                    )
                )
            else:
                norms.append(None)
        self.norms = nnx.List(norms)

    def __call__(self, x: jax.Array, *, train: bool = False) -> tuple[jax.Array, ...]:
        """Extract multi-scale NHWC feature maps.

        Args:
            x: Input image tensor of shape ``(B, H, W, C)``.
            train: Enables dropout and stochastic depth when ``True``.

        Returns:
            Tuple of NHWC feature maps for each stage in ``config.out_indices``
            at spatial strides ``4, 8, 16, 32``.
        """
        dtype = self.config.precision.to_dtype()
        x = x.astype(dtype)
        x = self.patch_embed(x)  # (B, Wh, Ww, C)
        b, wh, ww, c = x.shape
        x = x.reshape(b, wh * ww, c)
        x = self.pos_drop(x, deterministic=not train)

        outs: list[jax.Array] = []
        for i_layer, layer in enumerate(self.layers):
            x_out, h, w, x, wh, ww = layer(x, wh, ww, train=train)
            norm = self.norms[i_layer]
            if norm is not None:
                x_out = norm(x_out)
                outs.append(x_out.reshape(b, h, w, self.num_features[i_layer]))

        return tuple(outs)
