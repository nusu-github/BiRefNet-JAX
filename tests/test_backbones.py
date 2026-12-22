"""Behavioral and gradient tests for SwinTransformer and PVTv2 backbones."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from birefnet_jax.backbones import (
    PVTv2,
    PVTv2Config,
    SwinConfig,
    SwinTransformer,
    pvt_v2_b0,
    pvt_v2_b1,
    pvt_v2_b2,
    pvt_v2_b5,
    swin_v1_b,
    swin_v1_l,
    swin_v1_s,
    swin_v1_t,
)
from birefnet_jax.types import Precision


def _tiny_swin_config(*, window_size: int = 4, remat: bool = False) -> SwinConfig:
    return SwinConfig(
        embed_dim=16,
        depths=(2, 2, 2, 2),
        num_heads=(2, 2, 4, 8),
        window_size=window_size,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        remat=remat,
    )


def _tiny_pvt_config(*, remat: bool = False) -> PVTv2Config:
    return PVTv2Config(
        embed_dims=(16, 32, 64, 128),
        num_heads=(1, 2, 4, 8),
        mlp_ratios=(4.0, 4.0, 4.0, 4.0),
        depths=(2, 2, 2, 2),
        sr_ratios=(4, 2, 2, 1),
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        remat=remat,
    )


def test_swin_multi_scale_shapes_and_dynamic_window_padding() -> None:
    cfg = _tiny_swin_config(window_size=7)
    model = SwinTransformer(cfg, rngs=nnx.Rngs(0))

    # 100x84 is not a multiple of window_size=7 at any stage -> exercises dynamic padding
    # and PatchMerging odd-dimension padding.
    x = jax.random.normal(jax.random.key(1), (2, 100, 84, 3))
    outs = model(x, train=False)
    assert len(outs) == 4
    expected_shapes = [
        (2, 25, 21, 16),
        (2, 13, 11, 32),
        (2, 7, 6, 64),
        (2, 4, 3, 128),
    ]
    for feat, exp_shape in zip(outs, expected_shapes, strict=True):
        assert feat.shape == exp_shape
        assert bool(jnp.all(jnp.isfinite(feat)))


def test_swin_jit_and_remat_forward_grad_equivalence() -> None:
    cfg_no_remat = _tiny_swin_config(window_size=4, remat=False)
    cfg_remat = _tiny_swin_config(window_size=4, remat=True)

    m_plain = SwinTransformer(cfg_no_remat, rngs=nnx.Rngs(7))
    m_remat = SwinTransformer(cfg_remat, rngs=nnx.Rngs(7))
    x = jax.random.normal(jax.random.key(2), (2, 64, 64, 3))

    @nnx.jit
    def eval_fn(m: SwinTransformer, inp: jax.Array) -> tuple[jax.Array, ...]:
        return m(inp, train=False)

    y_eval_1 = eval_fn(m_plain, x)
    y_eval_2 = eval_fn(m_remat, x)
    for a, b in zip(y_eval_1, y_eval_2, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6)

    def loss_fn(m: SwinTransformer) -> jax.Array:
        feats = m(x, train=True)
        return jnp.sum(jnp.stack([jnp.mean(f**2) for f in feats]))

    l_plain, g_plain = nnx.value_and_grad(loss_fn)(m_plain)
    l_remat, g_remat = nnx.value_and_grad(loss_fn)(m_remat)

    np.testing.assert_allclose(float(l_plain), float(l_remat), rtol=1e-5, atol=1e-6)
    leaves_plain = jax.tree.leaves(g_plain)
    leaves_remat = jax.tree.leaves(g_remat)
    assert len(leaves_plain) == len(leaves_remat)
    for gp, gr in zip(leaves_plain, leaves_remat, strict=True):
        assert bool(jnp.all(jnp.isfinite(gp)))
        assert bool(jnp.all(jnp.isfinite(gr)))
        np.testing.assert_allclose(np.asarray(gp), np.asarray(gr), rtol=1e-4, atol=1e-5)


def test_swin_preset_configs_and_eval_determinism() -> None:
    presets = [
        (swin_v1_t(), (96, 192, 384, 768), 7),
        (swin_v1_s(), (96, 192, 384, 768), 7),
        (swin_v1_b(), (128, 256, 512, 1024), 12),
        (swin_v1_l(), (192, 384, 768, 1536), 12),
    ]
    for cfg, expected_channels, expected_ws in presets:
        assert cfg.out_channels == expected_channels
        assert cfg.window_size == expected_ws

    # Verify full swin_v1_t forward shapes at 224x224
    model = SwinTransformer(swin_v1_t(precision=Precision.FLOAT32), rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(3), (1, 224, 224, 3))
    out1 = model(x, train=False)
    out2 = model(x, train=False)
    expected_hw = [(56, 56, 96), (28, 28, 192), (14, 14, 384), (7, 7, 768)]
    for f1, f2, (h, w, c) in zip(out1, out2, expected_hw, strict=True):
        assert f1.shape == (1, h, w, c)
        np.testing.assert_array_equal(np.asarray(f1), np.asarray(f2))


def test_pvt_v2_shapes_presets_and_remat_grad_equivalence() -> None:
    for cfg, expected_dims in [
        (pvt_v2_b0(), (32, 64, 160, 256)),
        (pvt_v2_b1(), (64, 128, 320, 512)),
        (pvt_v2_b2(), (64, 128, 320, 512)),
        (pvt_v2_b5(), (64, 128, 320, 512)),
    ]:
        assert cfg.out_channels == expected_dims

    m_plain = PVTv2(_tiny_pvt_config(remat=False), rngs=nnx.Rngs(11))
    m_remat = PVTv2(_tiny_pvt_config(remat=True), rngs=nnx.Rngs(11))
    x = jax.random.normal(jax.random.key(4), (2, 64, 64, 3))

    feats_eval = m_plain(x, train=False)
    expected_shapes = [(2, 16, 16, 16), (2, 8, 8, 32), (2, 4, 4, 64), (2, 2, 2, 128)]
    for feat, exp_shape in zip(feats_eval, expected_shapes, strict=True):
        assert feat.shape == exp_shape
        assert bool(jnp.all(jnp.isfinite(feat)))

    def loss_fn(m: PVTv2) -> jax.Array:
        return jnp.sum(jnp.stack([jnp.mean(f**2) for f in m(x, train=True)]))

    l_plain, g_plain = nnx.value_and_grad(loss_fn)(m_plain)
    l_remat, g_remat = nnx.value_and_grad(loss_fn)(m_remat)

    np.testing.assert_allclose(float(l_plain), float(l_remat), rtol=1e-5, atol=1e-6)
    for gp, gr in zip(jax.tree.leaves(g_plain), jax.tree.leaves(g_remat), strict=True):
        assert bool(jnp.all(jnp.isfinite(gp)))
        np.testing.assert_allclose(np.asarray(gp), np.asarray(gr), rtol=1e-4, atol=1e-5)


def test_backbone_config_validation() -> None:
    with pytest.raises(ValueError, match="depths length"):
        SwinConfig(depths=(2, 2), num_heads=(2, 4, 8))
    with pytest.raises(ValueError, match="divisible"):
        PVTv2Config(embed_dims=(32, 64, 160, 256), num_heads=(3, 2, 5, 8))


@pytest.mark.parametrize(
    ("h", "w", "window_size", "shift_size"),
    [
        (8, 8, 4, 0),
        (8, 8, 4, 2),
        (5, 6, 4, 0),
        (5, 6, 4, 2),
    ],
)
def test_swin_custom_vjp_window_gathers_finite_difference_x64(
    h: int,
    w: int,
    window_size: int,
    shift_size: int,
    strict_promotion_guards: None,
) -> None:
    del strict_promotion_guards
    from jax import test_util as jtu

    from birefnet_jax.backbones._swin import (
        _gather_from_windows,
        _gather_to_windows,
        _window_gather_indices_np,
    )

    fwd_np, valid_np, rev_np = _window_gather_indices_np(h, w, window_size, shift_size)
    fwd_idx = jnp.asarray(fwd_np)
    fwd_valid = jnp.asarray(valid_np) if valid_np is not None else None
    rev_idx = jnp.asarray(rev_np)

    with jax.enable_x64(True):
        k1, k2 = jax.random.split(jax.random.key(37))
        x64 = jax.random.normal(k1, (2, h * w, 3), dtype=jnp.float64)
        win64 = jax.random.normal(k2, (2, fwd_np.shape[0], 3), dtype=jnp.float64)

        jtu.check_grads(
            lambda t: _gather_to_windows(jnp.asarray(t), fwd_idx, fwd_valid, rev_idx),
            (x64,),
            order=1,
            modes=["rev"],
            atol=1e-6,
            rtol=1e-6,
        )
        jtu.check_grads(
            lambda w_t: _gather_from_windows(jnp.asarray(w_t), fwd_idx, fwd_valid, rev_idx),
            (win64,),
            order=1,
            modes=["rev"],
            atol=1e-6,
            rtol=1e-6,
        )
