"""Numerical parity tests for BiRefNet modules, full models, and official HF weights."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from birefnet_jax.models import (
    ASPPDeformable,
    BackboneName,
    BasicDecBlk,
    BiRefNet,
    BiRefNetConfig,
    DeformableConv2d,
    bilinear_resize,
    birefnet_swin_t_config,
)
from birefnet_jax.weights import load_birefnet_weights, load_safetensors_state_dict

if TYPE_CHECKING:
    from pathlib import Path

torch = pytest.importorskip("torch")
from safetensors.torch import load_file as load_torch_safetensors  # noqa: E402
from torch.nn import functional as torch_f  # noqa: E402

from tests.parity._torch_refs import (  # noqa: E402
    build_upstream_birefnet,
    disable_stochastic_layers_nnx,
    disable_stochastic_layers_torch,
    import_upstream,
    load_torch_submodule_into_nnx,
    max_abs_diff,
    nchw_to_nhwc,
    nhwc_to_nchw,
    override_upstream_config,
    randomize_bn_and_deform_params,
    torch_state_dict_to_numpy,
)

pytestmark = pytest.mark.parity

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _make_realistic_test_image_nhwc(height: int, width: int) -> np.ndarray:
    """Create a realistic normalized RGB test image with clear foreground/background structure.

    Produces a smooth sky-to-ground gradient background with a textured, softly shaded
    central foreground object (ellipse + inner structure) so pretrained BiRefNet yields a
    meaningful non-trivial segmentation mask.
    """
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, height, dtype=np.float32),
        np.linspace(-1.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    # Background: sky blue at top transitioning to warm earth at bottom.
    t = 0.5 * (yy + 1.0)
    bg_r = 0.25 + 0.35 * t + 0.04 * np.sin(8.0 * xx)
    bg_g = 0.45 + 0.15 * t + 0.04 * np.cos(6.0 * yy)
    bg_b = 0.80 - 0.50 * t
    img = np.stack([bg_r, bg_g, bg_b], axis=-1)

    # Foreground: high-contrast central subject with smooth antialiasing and internal detail.
    dist = np.sqrt((xx / 0.38) ** 2 + ((yy - 0.05) / 0.52) ** 2)
    alpha = np.clip((1.0 - dist) * 18.0 + 0.5, 0.0, 1.0)[..., None]
    fg_r = 0.88 - 0.20 * (xx**2 + yy**2) + 0.06 * np.sin(24.0 * xx) * np.cos(24.0 * yy)
    fg_g = 0.22 + 0.18 * (0.5 - yy) + 0.05 * np.sin(18.0 * yy)
    fg_b = 0.18 + 0.12 * (xx + 0.5)
    fg = np.stack([fg_r, fg_g, fg_b], axis=-1)

    rgb = np.clip(alpha * fg + (1.0 - alpha) * img, 0.0, 1.0)
    norm = (rgb - _IMAGENET_MEAN[None, None, :]) / _IMAGENET_STD[None, None, :]
    return norm[None, ...].astype(np.float32)


def test_bilinear_resize_align_corners_parity() -> None:
    """Verify ``bilinear_resize(..., align_corners=True)`` matches PyTorch ``F.interpolate``."""
    rng = np.random.default_rng(200)
    cases = [
        ((2, 16, 16, 8), (64, 64)),
        ((2, 64, 64, 8), (32, 32)),
        ((1, 17, 23, 5), (51, 41)),
        ((2, 1, 1, 16), (16, 20)),
        ((2, 16, 20, 4), (1, 1)),
    ]
    worst = 0.0
    for in_shape, target_hw in cases:
        x_nhwc = rng.standard_normal(in_shape, dtype=np.float32)
        pt_out = nchw_to_nhwc(
            torch_f.interpolate(
                torch.from_numpy(nhwc_to_nchw(x_nhwc)),
                size=target_hw,
                mode="bilinear",
                align_corners=True,
            ).numpy()
        )
        jax_out = np.asarray(bilinear_resize(jnp.asarray(x_nhwc), target_hw, align_corners=True))
        worst = max(worst, max_abs_diff(jax_out, pt_out))
        np.testing.assert_allclose(
            jax_out,
            pt_out,
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"bilinear_resize mismatch for {in_shape} -> {target_hw}",
        )
    print(f"[parity] bilinear_resize(align_corners=True): max_abs_diff={worst:.3e}")


@pytest.mark.parametrize(
    ("kernel_size", "use_bias"),
    [(3, True), (7, False)],
)
def test_deformable_conv2d_forward_and_grad_parity(kernel_size: int, use_bias: bool) -> None:
    """Verify ``DeformableConv2d`` forward and grad parity with non-zero offsets & modulators."""
    torch.manual_seed(210 + kernel_size)
    deform_mod = import_upstream("models.modules.deform_conv")
    in_ch, out_ch = 8, 12
    padding = kernel_size // 2

    pt_dcn = deform_mod.DeformableConv2d(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=kernel_size,
        stride=1,
        padding=padding,
        bias=use_bias,
    )
    # Non-zero random offsets & modulators so deformable sampling and boundary zero-padding execute.
    randomize_bn_and_deform_params(
        pt_dcn, seed=210 + kernel_size, offset_std=0.6, modulator_std=0.7
    )
    pt_dcn.eval()

    jax_dcn = DeformableConv2d(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=kernel_size,
        stride=1,
        padding=padding,
        use_bias=use_bias,
        rngs=nnx.Rngs(0),
    )
    load_torch_submodule_into_nnx(pt_dcn, jax_dcn)

    rng = np.random.default_rng(220 + kernel_size)
    x_nhwc = rng.standard_normal((2, 12, 14, in_ch), dtype=np.float32)
    grad_out_nhwc = rng.standard_normal((2, 12, 14, out_ch), dtype=np.float32)

    # PyTorch forward + backward
    pt_x = torch.from_numpy(nhwc_to_nchw(x_nhwc)).requires_grad_(True)
    pt_y = pt_dcn(pt_x)
    pt_grad_out = torch.from_numpy(nhwc_to_nchw(grad_out_nhwc))
    pt_loss = (pt_y * pt_grad_out).sum()
    pt_loss.backward()

    # JAX forward + backward w.r.t. both model params and input x
    jax_x = jnp.asarray(x_nhwc)
    jax_grad_out = jnp.asarray(grad_out_nhwc)

    def loss_fn(model: DeformableConv2d, inp: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = model(inp)
        return jnp.sum(out * jax_grad_out), out

    (_, jax_y), (jax_param_grads, jax_x_grad) = nnx.value_and_grad(
        loss_fn, argnums=(0, 1), has_aux=True
    )(jax_dcn, jax_x)

    # Forward parity
    pt_y_nhwc = nchw_to_nhwc(pt_y.detach().numpy())
    jax_y_np = np.asarray(jax_y, dtype=np.float32)
    fwd_diff = max_abs_diff(jax_y_np, pt_y_nhwc)
    np.testing.assert_allclose(jax_y_np, pt_y_nhwc, rtol=1e-4, atol=1e-4)

    # Input gradient parity
    assert pt_x.grad is not None
    pt_x_grad_nhwc = nchw_to_nhwc(pt_x.grad.detach().numpy())
    x_grad_diff = max_abs_diff(np.asarray(jax_x_grad, dtype=np.float32), pt_x_grad_nhwc)
    np.testing.assert_allclose(
        np.asarray(jax_x_grad, dtype=np.float32), pt_x_grad_nhwc, rtol=1e-3, atol=1e-3
    )

    # Parameter gradient parity for offset_conv, modulator_conv, and regular_conv
    param_grad_diff = 0.0
    for sub_name in ("offset_conv", "modulator_conv", "regular_conv"):
        pt_sub = getattr(pt_dcn, sub_name)
        jax_sub_grad = jax_param_grads[sub_name]
        pt_w_grad_hwio = np.transpose(pt_sub.weight.grad.detach().numpy(), (2, 3, 1, 0))
        jax_w_grad = np.asarray(jax_sub_grad["kernel"][...], dtype=np.float32)
        param_grad_diff = max(param_grad_diff, max_abs_diff(jax_w_grad, pt_w_grad_hwio))
        np.testing.assert_allclose(
            jax_w_grad,
            pt_w_grad_hwio,
            rtol=1e-3,
            atol=1e-3,
            err_msg=f"Kernel grad mismatch in {sub_name} (k={kernel_size})",
        )
        if pt_sub.bias is not None:
            jax_b_grad = np.asarray(jax_sub_grad["bias"][...], dtype=np.float32)
            pt_b_grad = pt_sub.bias.grad.detach().numpy()
            param_grad_diff = max(param_grad_diff, max_abs_diff(jax_b_grad, pt_b_grad))
            np.testing.assert_allclose(
                jax_b_grad,
                pt_b_grad,
                rtol=1e-3,
                atol=1e-3,
                err_msg=f"Bias grad mismatch in {sub_name} (k={kernel_size})",
            )
    print(
        f"[parity] DeformableConv2d(k={kernel_size}): fwd={fwd_diff:.3e}, "
        f"x_grad={x_grad_diff:.3e}, param_grad={param_grad_diff:.3e}"
    )


def test_aspp_deformable_parity() -> None:
    """Verify ``ASPPDeformable`` forward parity with non-zero offsets, modulators, and BN stats."""
    torch.manual_seed(230)
    with override_upstream_config(batch_size=8):
        aspp_mod = import_upstream("models.modules.aspp")
        pt_aspp = aspp_mod.ASPPDeformable(in_channels=32, out_channels=32)

    randomize_bn_and_deform_params(pt_aspp, seed=230, offset_std=0.25, modulator_std=0.5)
    pt_aspp.eval()

    jax_aspp = ASPPDeformable(in_channels=32, out_channels=32, use_bn=True, rngs=nnx.Rngs(0))
    load_torch_submodule_into_nnx(pt_aspp, jax_aspp)

    rng = np.random.default_rng(231)
    x_nhwc = rng.standard_normal((2, 16, 16, 32), dtype=np.float32)

    with torch.no_grad():
        pt_y = nchw_to_nhwc(pt_aspp(torch.from_numpy(nhwc_to_nchw(x_nhwc))).numpy())
    jax_y = np.asarray(jax_aspp(jnp.asarray(x_nhwc), train=False), dtype=np.float32)

    np.testing.assert_allclose(jax_y, pt_y, rtol=1e-4, atol=1e-4)
    print(f"[parity] ASPPDeformable: max_abs_diff={max_abs_diff(jax_y, pt_y):.3e}")


def test_basic_dec_blk_parity() -> None:
    """Verify ``BasicDecBlk`` (with ``ASPPDeformable``) forward parity against upstream."""
    torch.manual_seed(240)
    with override_upstream_config(
        batch_size=8, dec_att="ASPPDeformable", dec_channels_inter="fixed"
    ):
        dec_mod = import_upstream("models.modules.decoder_blocks")
        pt_blk = dec_mod.BasicDecBlk(in_channels=96, out_channels=48)

    randomize_bn_and_deform_params(pt_blk, seed=240, offset_std=0.25, modulator_std=0.5)
    pt_blk.eval()

    jax_blk = BasicDecBlk(in_channels=96, out_channels=48, use_bn=True, rngs=nnx.Rngs(0))
    load_torch_submodule_into_nnx(pt_blk, jax_blk)

    rng = np.random.default_rng(241)
    x_nhwc = rng.standard_normal((1, 16, 16, 96), dtype=np.float32)

    with torch.no_grad():
        pt_y = nchw_to_nhwc(pt_blk(torch.from_numpy(nhwc_to_nchw(x_nhwc))).numpy())
    jax_y = np.asarray(jax_blk(jnp.asarray(x_nhwc), train=False), dtype=np.float32)

    np.testing.assert_allclose(jax_y, pt_y, rtol=1e-4, atol=1e-4)
    print(f"[parity] BasicDecBlk: max_abs_diff={max_abs_diff(jax_y, pt_y):.3e}")


@pytest.mark.parametrize(
    ("bb_name", "jax_backbone"),
    [
        ("swin_v1_t", BackboneName.SWIN_V1_T),
        ("pvt_v2_b0", BackboneName.PVT_V2_B0),
    ],
)
def test_full_birefnet_random_eval_and_train_parity(
    bb_name: str,
    jax_backbone: BackboneName,
) -> None:
    """Verify full ``BiRefNet`` parity in eval mode and train mode (multi-scale + GDT)."""
    torch.manual_seed(250 if bb_name == "swin_v1_t" else 251)
    pt_model = build_upstream_birefnet(bb=bb_name, bb_pretrained=False, batch_size=8)
    randomize_bn_and_deform_params(
        pt_model,
        seed=250 if bb_name == "swin_v1_t" else 251,
        offset_std=0.15,
        modulator_std=0.35,
    )

    jax_cfg = BiRefNetConfig(backbone=jax_backbone)
    jax_model = BiRefNet(jax_cfg, rngs=nnx.Rngs(0))
    report = load_birefnet_weights(jax_model, torch_state_dict_to_numpy(pt_model), strict=True)
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()

    rng = np.random.default_rng(252)

    @nnx.jit
    def jax_eval_step(model: BiRefNet, x: jax.Array) -> tuple[jax.Array, ...]:
        return model(x, train=False).preds

    @nnx.jit
    def jax_train_step(
        model: BiRefNet, x: jax.Array
    ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        out = model(x, train=True)
        return out.preds, out.gdt_preds, out.gdt_labels

    # 1. Eval mode parity (train=False)
    pt_model.eval()
    x_eval_nhwc = rng.standard_normal((1, 128, 128, 3), dtype=np.float32)
    with torch.no_grad():
        pt_eval_outs = pt_model(torch.from_numpy(nhwc_to_nchw(x_eval_nhwc)))
    jax_eval_preds = jax_eval_step(jax_model, jnp.asarray(x_eval_nhwc))

    assert len(pt_eval_outs) == 1
    assert len(jax_eval_preds) == 1

    pt_logits = nchw_to_nhwc(pt_eval_outs[0].numpy())
    jax_logits = np.asarray(jax_eval_preds[0], dtype=np.float32)
    assert jax_logits.shape == pt_logits.shape == (1, 128, 128, 1)
    eval_diff = max_abs_diff(jax_logits, pt_logits)
    np.testing.assert_allclose(jax_logits, pt_logits, rtol=2e-4, atol=2e-4)

    # 2. Train mode parity (train=True): multi-scale preds (m4..p1_out) + GDT preds & labels.
    # Disable stochastic dropout/drop-path so train-mode BatchNorm, ms_supervision, and GDT values
    # can be compared deterministically element-for-element.
    disable_stochastic_layers_torch(pt_model)
    disable_stochastic_layers_nnx(jax_model)
    pt_model.train()

    x_train_nhwc = rng.standard_normal((2, 128, 128, 3), dtype=np.float32)
    with torch.no_grad():
        pt_train_raw = pt_model(torch.from_numpy(nhwc_to_nchw(x_train_nhwc)))
    (pt_gdt_preds, pt_gdt_labels), pt_scaled_preds = pt_train_raw[0]
    jax_train_preds, jax_train_gdt_preds, jax_train_gdt_labels = jax_train_step(
        jax_model, jnp.asarray(x_train_nhwc)
    )

    assert len(jax_train_preds) == len(pt_scaled_preds) == 4
    assert len(jax_train_gdt_preds) == len(pt_gdt_preds) == 3
    assert len(jax_train_gdt_labels) == len(pt_gdt_labels) == 3

    # Train mode chains five 1x1 global_avg_pool BatchNorm layers (B=2), where 1/sqrt(eps=1e-5)
    # conditioning amplifies ~1 ULP FP32 input differences across stages; check both tight
    # mean absolute error (< 1e-2) and bounded worst-case element error.
    train_pred_max = 0.0
    for idx, (pt_p, jax_p) in enumerate(zip(pt_scaled_preds, jax_train_preds, strict=True)):
        pt_np = nchw_to_nhwc(pt_p.numpy())
        jax_np = np.asarray(jax_p, dtype=np.float32)
        assert jax_np.shape == pt_np.shape
        train_pred_max = max(train_pred_max, max_abs_diff(jax_np, pt_np))
        assert float(np.mean(np.abs(jax_np - pt_np))) < 1e-2
        np.testing.assert_allclose(
            jax_np,
            pt_np,
            rtol=1e-1,
            atol=1e-1,
            err_msg=f"{bb_name} train pred[{idx}] mismatch",
        )

    train_gdt_max = 0.0
    for idx, (pt_gp, jax_gp) in enumerate(zip(pt_gdt_preds, jax_train_gdt_preds, strict=True)):
        pt_np = nchw_to_nhwc(pt_gp.numpy())
        jax_np = np.asarray(jax_gp, dtype=np.float32)
        assert jax_np.shape == pt_np.shape
        train_gdt_max = max(train_gdt_max, max_abs_diff(jax_np, pt_np))
        assert float(np.mean(np.abs(jax_np - pt_np))) < 1e-2
        np.testing.assert_allclose(
            jax_np,
            pt_np,
            rtol=1e-1,
            atol=1e-1,
            err_msg=f"{bb_name} train gdt_pred[{idx}] mismatch",
        )

    for idx, (pt_gl, jax_gl) in enumerate(zip(pt_gdt_labels, jax_train_gdt_labels, strict=True)):
        pt_np = nchw_to_nhwc(pt_gl.numpy())
        jax_np = np.asarray(jax_gl, dtype=np.float32)
        assert jax_np.shape == pt_np.shape
        train_gdt_max = max(train_gdt_max, max_abs_diff(jax_np, pt_np))
        assert float(np.mean(np.abs(jax_np - pt_np))) < 1e-2
        np.testing.assert_allclose(
            jax_np,
            pt_np,
            rtol=1e-1,
            atol=1e-1,
            err_msg=f"{bb_name} train gdt_label[{idx}] mismatch",
        )

    print(
        f"[parity] BiRefNet({bb_name}) random: eval={eval_diff:.3e}, "
        f"train_preds={train_pred_max:.3e}, train_gdt={train_gdt_max:.3e}"
    )

    # 3. Tight train=True parity without BatchNorm (upstream batch_size=1 -> Identity)
    # proving exact m4..p1_out, gdt_preds, and gdt_labels parity free of GAP-BN amplification.
    torch.manual_seed(260 if bb_name == "swin_v1_t" else 261)
    pt_nobn = build_upstream_birefnet(bb=bb_name, bb_pretrained=False, batch_size=1)
    randomize_bn_and_deform_params(
        pt_nobn,
        seed=260 if bb_name == "swin_v1_t" else 261,
        offset_std=0.15,
        modulator_std=0.35,
    )
    jax_nobn = BiRefNet(BiRefNetConfig(backbone=jax_backbone, use_bn=False), rngs=nnx.Rngs(0))
    nobn_report = load_birefnet_weights(jax_nobn, torch_state_dict_to_numpy(pt_nobn), strict=True)
    assert nobn_report.missing_keys == ()
    assert nobn_report.unexpected_keys == ()
    disable_stochastic_layers_torch(pt_nobn)
    disable_stochastic_layers_nnx(jax_nobn)
    pt_nobn.train()

    with torch.no_grad():
        pt_nobn_raw = pt_nobn(torch.from_numpy(nhwc_to_nchw(x_train_nhwc)))
    (pt_nobn_gdt_p, pt_nobn_gdt_l), pt_nobn_preds = pt_nobn_raw[0]
    jax_nobn_preds, jax_nobn_gdt_p, jax_nobn_gdt_l = jax_train_step(
        jax_nobn, jnp.asarray(x_train_nhwc)
    )

    for idx, (pt_p, jax_p) in enumerate(zip(pt_nobn_preds, jax_nobn_preds, strict=True)):
        np.testing.assert_allclose(
            np.asarray(jax_p, dtype=np.float32),
            nchw_to_nhwc(pt_p.numpy()),
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"{bb_name} train (use_bn=False) pred[{idx}] mismatch",
        )
    for idx, (pt_gp, jax_gp) in enumerate(zip(pt_nobn_gdt_p, jax_nobn_gdt_p, strict=True)):
        np.testing.assert_allclose(
            np.asarray(jax_gp, dtype=np.float32),
            nchw_to_nhwc(pt_gp.numpy()),
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"{bb_name} train (use_bn=False) gdt_pred[{idx}] mismatch",
        )
    for idx, (pt_gl, jax_gl) in enumerate(zip(pt_nobn_gdt_l, jax_nobn_gdt_l, strict=True)):
        np.testing.assert_allclose(
            np.asarray(jax_gl, dtype=np.float32),
            nchw_to_nhwc(pt_gl.numpy()),
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"{bb_name} train (use_bn=False) gdt_label[{idx}] mismatch",
        )

    jax.clear_caches()
    gc.collect()


def test_official_birefnet_lite_pretrained_parity(birefnet_lite_weights_path: Path) -> None:
    """Verify official HuggingFace ``ZhengPeng7/BiRefNet_lite`` weights match upstream PyTorch.

    Loads the exact ``model.safetensors`` checkpoint into both upstream PyTorch ``BiRefNet``
    and JAX ``BiRefNet`` (FP32) and asserts tight logit/probability parity and IoU > 0.9999
    on a realistic synthetic image at 512x512 and 1024x1024.
    """
    assert birefnet_lite_weights_path.is_file()

    pt_model = build_upstream_birefnet(bb="swin_v1_t", bb_pretrained=False, batch_size=8)
    pt_sd = load_torch_safetensors(str(birefnet_lite_weights_path), device="cpu")
    pt_model.load_state_dict(pt_sd, strict=True)
    pt_model.float()
    pt_model.eval()
    del pt_sd

    jax_model = BiRefNet(birefnet_swin_t_config(), rngs=nnx.Rngs(0))
    np_sd = load_safetensors_state_dict(birefnet_lite_weights_path)
    report = load_birefnet_weights(jax_model, np_sd, strict=True)
    del np_sd
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()
    assert report.loaded_count + len(report.skipped_keys) == 586

    @nnx.jit
    def jax_forward(model: BiRefNet, x: jax.Array) -> jax.Array:
        return model(x, train=False).preds[-1]

    for height, width in ((512, 512), (1024, 1024)):
        img_nhwc = _make_realistic_test_image_nhwc(height, width)

        with torch.no_grad():
            pt_logits_t = pt_model(torch.from_numpy(nhwc_to_nchw(img_nhwc)))[-1]
        pt_logits = nchw_to_nhwc(pt_logits_t.numpy())
        pt_probs = 1.0 / (1.0 + np.exp(-pt_logits.astype(np.float64)))
        del pt_logits_t

        jax_logits = np.asarray(jax_forward(jax_model, jnp.asarray(img_nhwc)), dtype=np.float32)
        jax_probs = 1.0 / (1.0 + np.exp(-jax_logits.astype(np.float64)))

        assert jax_logits.shape == pt_logits.shape == (1, height, width, 1)
        assert np.all(np.isfinite(jax_logits))

        logit_diff = max_abs_diff(jax_logits, pt_logits)
        prob_diff = max_abs_diff(jax_probs, pt_probs)

        pt_mask = pt_probs > 0.5
        jax_mask = jax_probs > 0.5
        inter = int(np.logical_and(pt_mask, jax_mask).sum())
        union = int(np.logical_or(pt_mask, jax_mask).sum())
        assert union > 0, "Expected non-empty foreground prediction on synthetic test image"
        iou = inter / union

        assert logit_diff < 5e-3, (
            f"BiRefNet_lite {height}x{width} logit max_abs_diff={logit_diff:.3e}"
        )
        assert prob_diff < 1e-3, f"BiRefNet_lite {height}x{width} prob max_abs_diff={prob_diff:.3e}"
        assert iou > 0.9999, f"BiRefNet_lite {height}x{width} mask IoU={iou:.6f} <= 0.9999"
        print(
            f"[parity] Official BiRefNet_lite {height}x{width}: "
            f"logit_max_abs={logit_diff:.3e}, prob_max_abs={prob_diff:.3e}, "
            f"mask_IoU={iou:.6f}, fg_ratio={float(jax_mask.mean()):.4f}"
        )

        # Free compiled executable and buffers before moving to 1024x1024 (6 GB VRAM budget).
        jax.clear_caches()
        gc.collect()
