"""Behavioral, numerical, and gradient tests for BiRefNet core models and ops."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import birefnet_jax.backbones._pvt_v2 as pvt_mod
import birefnet_jax.backbones._swin as swin_mod
import birefnet_jax.models._birefnet as birefnet_mod
from birefnet_jax.backbones import PVTv2Config, SwinConfig
from birefnet_jax.models import (
    ASPP,
    ASPPDeformable,
    BackboneName,
    BasicDecBlk,
    BasicLatBlk,
    BiRefNet,
    BiRefNetConfig,
    DecoderAttentionType,
    DecoderBlockType,
    DeformableConv2d,
    MultiScaleInputMode,
    ResBlk,
    SqueezeBlockType,
    bilinear_resize,
    birefnet_pvt_b2_config,
    birefnet_swin_l_config,
    birefnet_swin_t_config,
    fold_eval_batch_norms,
)
from birefnet_jax.types import Precision


def _tiny_birefnet_config(
    *,
    remat: bool = False,
    dec_att: DecoderAttentionType = DecoderAttentionType.ASPP_DEFORMABLE,
    dec_blk: DecoderBlockType = DecoderBlockType.BASIC_DEC_BLK,
    mul_scl_ipt: MultiScaleInputMode = MultiScaleInputMode.CAT,
    out_ref: bool = True,
    ms_supervision: bool = True,
    auxiliary_classification: bool = False,
    use_pvt: bool = False,
) -> BiRefNetConfig:
    bb_cfg: SwinConfig | PVTv2Config
    if use_pvt:
        bb_cfg = PVTv2Config(
            embed_dims=(16, 32, 64, 128),
            num_heads=(1, 2, 4, 8),
            mlp_ratios=(2.0, 2.0, 2.0, 2.0),
            depths=(1, 1, 1, 1),
            sr_ratios=(2, 2, 1, 1),
            drop_path_rate=0.0,
        )
        bb_name = BackboneName.PVT_V2_B0
    else:
        bb_cfg = SwinConfig(
            embed_dim=16,
            depths=(2, 2, 2, 2),
            num_heads=(2, 2, 4, 8),
            window_size=4,
            mlp_ratio=2.0,
            drop_path_rate=0.0,
        )
        bb_name = BackboneName.SWIN_V1_T
    return BiRefNetConfig(
        backbone=bb_name,
        backbone_config=bb_cfg,
        mul_scl_ipt=mul_scl_ipt,
        cxt_num=3,
        dec_att=dec_att,
        squeeze_block=SqueezeBlockType.BASIC_DEC_BLK_X1,
        dec_blk=dec_blk,
        ms_supervision=ms_supervision,
        out_ref=out_ref,
        auxiliary_classification=auxiliary_classification,
        num_classes=10,
        remat=remat,
    )


def test_bilinear_resize_align_corners_exact_values_and_gradients() -> None:
    # Linear ramp f(y, x) = 2*y + 3*x must be reproduced exactly by bilinear interpolation.
    h_in, w_in = 4, 5
    ys = jnp.arange(h_in, dtype=jnp.float32)[:, None]
    xs = jnp.arange(w_in, dtype=jnp.float32)[None, :]
    ramp = (2.0 * ys + 3.0 * xs)[None, :, :, None]

    resized = bilinear_resize(ramp, (7, 9), align_corners=True)
    assert resized.shape == (1, 7, 9, 1)
    # Corners must match input corners identically.
    np.testing.assert_allclose(float(resized[0, 0, 0, 0]), float(ramp[0, 0, 0, 0]), atol=1e-6)
    np.testing.assert_allclose(float(resized[0, -1, -1, 0]), float(ramp[0, -1, -1, 0]), atol=1e-6)
    # Exact analytic values everywhere on the affine grid.
    ty = jnp.linspace(0.0, h_in - 1, 7)[:, None]
    tx = jnp.linspace(0.0, w_in - 1, 9)[None, :]
    expected = (2.0 * ty + 3.0 * tx)[None, :, :, None]
    np.testing.assert_allclose(np.asarray(resized), np.asarray(expected), atol=1e-5)

    # 1x1 broadcast (used by ASPP global_avg_pool) and downsample to 1x1.
    single = jnp.array([[[[3.5, -1.25]]]], dtype=jnp.float32)
    up = bilinear_resize(single, (5, 6), align_corners=True)
    np.testing.assert_allclose(np.asarray(up), np.broadcast_to(np.asarray(single), (1, 5, 6, 2)))
    down = bilinear_resize(ramp, (1, 1), align_corners=True)
    np.testing.assert_allclose(float(down[0, 0, 0, 0]), float(ramp[0, 0, 0, 0]))

    # align_corners=False path and gradient finiteness.
    out_false = bilinear_resize(ramp, (8, 10), align_corners=False)
    assert out_false.shape == (1, 8, 10, 1)
    grad_x = jax.grad(lambda z: jnp.sum(bilinear_resize(z, (7, 9), align_corners=True) ** 2))(ramp)
    assert bool(jnp.all(jnp.isfinite(grad_x)))
    assert float(jnp.sum(jnp.abs(grad_x))) > 0.0


@pytest.mark.parametrize("kernel_size", [1, 3, 7])
def test_deformable_conv2d_zero_offset_matches_standard_conv(kernel_size: int) -> None:
    padding = kernel_size // 2
    dconv = DeformableConv2d(
        in_channels=8,
        out_channels=12,
        kernel_size=kernel_size,
        stride=1,
        padding=padding,
        use_bias=True,
        rngs=nnx.Rngs(42),
    )
    ref_conv = nnx.Conv(
        in_features=8,
        out_features=12,
        kernel_size=(kernel_size, kernel_size),
        strides=(1, 1),
        padding=((padding, padding), (padding, padding)),
        use_bias=True,
        rngs=nnx.Rngs(99),
    )
    # Copy exact weights & bias from DeformableConv2d.regular_conv into ref_conv.
    ref_conv.kernel[...] = dconv.regular_conv.kernel[...]
    assert ref_conv.bias is not None
    assert dconv.regular_conv.bias is not None
    ref_conv.bias[...] = dconv.regular_conv.bias[...]

    x = jax.random.normal(jax.random.key(5), (2, 16, 16, 8))
    y_deform = dconv(x)
    y_std = ref_conv(x)
    np.testing.assert_allclose(np.asarray(y_deform), np.asarray(y_std), rtol=1e-5, atol=1e-5)


def test_deformable_conv2d_nonzero_offset_and_full_gradients() -> None:
    dconv = DeformableConv2d(
        in_channels=6,
        out_channels=8,
        kernel_size=3,
        stride=1,
        padding=1,
        use_bias=False,
        rngs=nnx.Rngs(7),
    )
    # Give non-zero offset and modulator weights to exercise bilinear sampling & boundary zeroing.
    dconv.offset_conv.kernel[...] = (
        jax.random.normal(jax.random.key(8), dconv.offset_conv.kernel[...].shape) * 0.25
    )
    dconv.modulator_conv.kernel[...] = (
        jax.random.normal(jax.random.key(9), dconv.modulator_conv.kernel[...].shape) * 0.25
    )

    x = jax.random.normal(jax.random.key(10), (2, 12, 12, 6))

    def loss_fn(m: DeformableConv2d, inp: jax.Array) -> jax.Array:
        return jnp.mean(m(inp) ** 2)

    (loss, (grad_m, grad_x)) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(dconv, x)
    assert bool(jnp.isfinite(loss))
    assert bool(jnp.all(jnp.isfinite(grad_x)))
    assert float(jnp.linalg.norm(grad_x)) > 0.0

    # Verify non-zero finite gradients for offset_conv, modulator_conv, and regular_conv.
    for name in ("offset_conv", "modulator_conv", "regular_conv"):
        sub_grad = getattr(grad_m, name)
        k_grad = sub_grad.kernel[...]
        assert bool(jnp.all(jnp.isfinite(k_grad))), f"Non-finite gradient in {name}"
        assert float(jnp.linalg.norm(k_grad)) > 0.0, f"Zero gradient in {name}"


def test_deformable_conv2d_out_of_bounds_samples_zero() -> None:
    # Single-tap 1x1 deformable conv shifted far out of bounds must return strictly 0.
    dconv = DeformableConv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=1,
        stride=1,
        padding=0,
        use_bias=False,
        rngs=nnx.Rngs(0),
    )
    assert dconv.offset_conv.bias is not None
    dconv.offset_conv.bias[...] = jnp.array([100.0, 100.0], dtype=jnp.float32)
    x = jnp.ones((1, 4, 4, 3), dtype=jnp.float32)
    y = dconv(x)
    np.testing.assert_array_equal(np.asarray(y), np.zeros((1, 4, 4, 3), dtype=jnp.float32))


def test_aspp_and_decoder_blocks_forward() -> None:
    x = jax.random.normal(jax.random.key(12), (2, 16, 16, 32))
    aspp = ASPP(32, 32, output_stride=16, inter_channels=16, rngs=nnx.Rngs(0))
    aspp_def = ASPPDeformable(
        32, 32, parallel_block_sizes=(1, 3, 5), inter_channels=16, rngs=nnx.Rngs(1)
    )
    dec_basic = BasicDecBlk(32, 24, dec_att=DecoderAttentionType.ASPP, rngs=nnx.Rngs(2))
    dec_res = ResBlk(32, 24, dec_att=DecoderAttentionType.NONE, rngs=nnx.Rngs(3))
    lat = BasicLatBlk(32, 24, rngs=nnx.Rngs(4))

    for mod in (aspp, aspp_def):
        y = mod(x, train=False)
        assert y.shape == (2, 16, 16, 32)
        assert bool(jnp.all(jnp.isfinite(y)))
    for mod in (dec_basic, dec_res):
        y = mod(x, train=True)
        assert y.shape == (2, 16, 16, 24)
        assert bool(jnp.all(jnp.isfinite(y)))
    assert lat(x).shape == (2, 16, 16, 24)


def test_birefnet_train_vs_eval_output_structure_and_cls_head() -> None:
    cfg = _tiny_birefnet_config(auxiliary_classification=True)
    model = BiRefNet(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(13), (2, 64, 64, 3))

    out_eval = model(x, train=False)
    assert len(out_eval.preds) == 1
    assert out_eval.preds[0].shape == (2, 64, 64, 1)
    assert out_eval.gdt_preds == ()
    assert out_eval.gdt_labels == ()
    assert out_eval.class_logits is None

    out_train = model(x, train=True)
    assert len(out_train.preds) == 4
    assert [p.shape for p in out_train.preds] == [
        (2, 2, 2, 1),
        (2, 4, 4, 1),
        (2, 8, 8, 1),
        (2, 64, 64, 1),
    ]
    assert len(out_train.gdt_preds) == 3
    assert [g.shape for g in out_train.gdt_preds] == [
        (2, 2, 2, 1),
        (2, 4, 4, 1),
        (2, 8, 8, 1),
    ]
    assert len(out_train.gdt_labels) == 3
    assert all(lbl.shape == (2, 64, 64, 1) for lbl in out_train.gdt_labels)
    assert out_train.class_logits is not None
    assert out_train.class_logits.shape == (2, 10)
    for arr in (
        *out_train.preds,
        *out_train.gdt_preds,
        *out_train.gdt_labels,
        out_train.class_logits,
    ):
        assert bool(jnp.all(jnp.isfinite(arr)))


def test_birefnet_remat_forward_and_gradient_equivalence() -> None:
    # Verify exact forward+gradient equivalence between remat=False and remat=True
    # across Swin backbone blocks, squeeze module, and all 4 decoder stages.
    m_plain = BiRefNet(
        _tiny_birefnet_config(remat=False, dec_att=DecoderAttentionType.NONE),
        rngs=nnx.Rngs(21),
    )
    m_remat = BiRefNet(
        _tiny_birefnet_config(remat=True, dec_att=DecoderAttentionType.NONE),
        rngs=nnx.Rngs(21),
    )
    x = jax.random.normal(jax.random.key(14), (2, 64, 64, 3))

    @nnx.jit
    def compute_vg(m: BiRefNet) -> tuple[jax.Array, nnx.State]:
        def loss_fn(model: BiRefNet) -> jax.Array:
            out = model(x, train=True)
            pix = jnp.sum(jnp.stack([jnp.mean(p**2) for p in out.preds]))
            gdt = jnp.sum(jnp.stack([jnp.mean(g**2) for g in out.gdt_preds]))
            return pix + gdt

        return nnx.value_and_grad(loss_fn)(m)

    l_plain, g_plain = compute_vg(m_plain)
    l_remat, g_remat = compute_vg(m_remat)

    np.testing.assert_allclose(float(l_plain), float(l_remat), rtol=1e-5, atol=1e-6)
    for gp, gr in zip(jax.tree.leaves(g_plain), jax.tree.leaves(g_remat), strict=True):
        assert bool(jnp.all(jnp.isfinite(gp)))
        assert bool(jnp.all(jnp.isfinite(gr)))
        np.testing.assert_allclose(np.asarray(gp), np.asarray(gr), rtol=1e-4, atol=1e-5)

    # Also verify full ASPPDeformable + remat=True produces finite non-zero gradients.
    m_deform_remat = BiRefNet(
        _tiny_birefnet_config(remat=True, dec_att=DecoderAttentionType.ASPP_DEFORMABLE),
        rngs=nnx.Rngs(22),
    )
    l_def, g_def = compute_vg(m_deform_remat)
    assert bool(jnp.isfinite(l_def))
    def_leaves = jax.tree.leaves(g_def)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in def_leaves)
    assert any(float(jnp.linalg.norm(g)) > 0.0 for g in def_leaves)


def test_birefnet_pvt_v2_and_factory_configs() -> None:
    m_pvt = BiRefNet(
        _tiny_birefnet_config(use_pvt=True, dec_att=DecoderAttentionType.ASPP), rngs=nnx.Rngs(3)
    )
    x = jax.random.normal(jax.random.key(15), (1, 64, 64, 3))
    out = m_pvt(x, train=False)
    assert out.preds[0].shape == (1, 64, 64, 1)
    assert bool(jnp.all(jnp.isfinite(out.preds[0])))

    cfg_l = birefnet_swin_l_config(precision=Precision.BFLOAT16, remat=True)
    cfg_t = birefnet_swin_t_config()
    cfg_p = birefnet_pvt_b2_config()
    assert cfg_l.lateral_channels == (3072, 1536, 768, 384)
    assert cfg_t.lateral_channels == (1536, 768, 384, 192)
    assert cfg_p.lateral_channels == (1024, 640, 256, 128)
    assert cfg_l.precision is Precision.BFLOAT16
    assert cfg_l.remat is True


def test_birefnet_config_validation() -> None:
    with pytest.raises(ValueError, match="out_ref=True requires ms_supervision=True"):
        BiRefNetConfig(ms_supervision=False, out_ref=True)
    with pytest.raises(ValueError, match="cxt_num"):
        BiRefNetConfig(cxt_num=4)


def test_fold_eval_batch_norms_and_chunked_highres_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Rectangular 96x160 input exercises window padding, strip padding, and non-square tiling.
    x = jax.random.normal(jax.random.key(71), (2, 96, 160, 3), dtype=jnp.float32)

    swin_model = BiRefNet(_tiny_birefnet_config(use_pvt=False), rngs=nnx.Rngs(72))
    ref_swin = np.asarray(swin_model(x, train=False).preds[-1])

    folded_model = fold_eval_batch_norms(swin_model, inplace=False)
    # Source model keeps BatchNorms; folded model clears them and matches forward identically.
    assert swin_model.decoder.decoder_block1.bn_in is not None
    assert folded_model.decoder.decoder_block1.bn_in is None
    assert len(jax.tree.leaves(nnx.state(folded_model))) < len(
        jax.tree.leaves(nnx.state(swin_model))
    )
    np.testing.assert_allclose(
        np.asarray(folded_model(x, train=False).preds[-1]),
        ref_swin,
        atol=1e-5,
        rtol=1e-5,
    )

    # Force 2 KiB memory caps so Swin WindowAttention (including non-divisible window padding),
    # SwinMlp, PVTv2 SR-Attention, and ipt_blk1 strip tiling all split into multi-chunk
    # jax.lax.map loops, and verify exact forward and reverse-mode gradient parity.
    grad_swin_base = BiRefNet(
        _tiny_birefnet_config(use_pvt=False, dec_att=DecoderAttentionType.NONE),
        rngs=nnx.Rngs(74),
    )

    def _loss(m: BiRefNet) -> jax.Array:
        return jnp.mean(m(x, train=True).preds[-1] ** 2)

    train_clone_ref = nnx.clone(grad_swin_base)
    train_clone_chk = nnx.clone(grad_swin_base)
    ref_loss, ref_grads = nnx.value_and_grad(_loss)(train_clone_ref)

    pvt_model = BiRefNet(
        _tiny_birefnet_config(use_pvt=True, dec_att=DecoderAttentionType.ASPP),
        rngs=nnx.Rngs(73),
    )
    ref_pvt = np.asarray(pvt_model(x, train=False).preds[-1])

    monkeypatch.setattr(swin_mod, "_MAX_WINDOW_ATTN_BYTES", 2048)
    monkeypatch.setattr(swin_mod, "_MAX_MLP_HIDDEN_BYTES", 2048)
    monkeypatch.setattr(pvt_mod, "_MAX_SR_ATTN_BYTES", 2048)
    monkeypatch.setattr(birefnet_mod, "_MAX_IPT_STRIP_BYTES", 2048)

    np.testing.assert_allclose(
        np.asarray(swin_model(x, train=False).preds[-1]),
        ref_swin,
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(pvt_model(x, train=False).preds[-1]),
        ref_pvt,
        atol=1e-5,
        rtol=1e-5,
    )
    chunk_loss, chunk_grads = nnx.value_and_grad(_loss)(train_clone_chk)
    np.testing.assert_allclose(float(chunk_loss), float(ref_loss), atol=1e-5, rtol=1e-5)
    for g_ref, g_chk in zip(jax.tree.leaves(ref_grads), jax.tree.leaves(chunk_grads), strict=True):
        np.testing.assert_allclose(np.asarray(g_chk), np.asarray(g_ref), atol=1e-5, rtol=1e-5)
