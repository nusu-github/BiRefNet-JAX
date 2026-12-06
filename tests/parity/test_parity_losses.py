"""Numerical parity tests for BiRefNet-JAX losses vs upstream ``_references/BiRefNet/loss.py``."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from birefnet_jax.losses import (
    PixLossConfig,
    bce_with_logits_loss,
    compute_birefnet_loss,
    contour_loss,
    iou_loss,
    laplacian_edge_map,
    mae_loss,
    mse_loss,
    ssim_loss,
    structure_loss,
    thr_reg_loss,
)

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from torch.nn import functional as torch_f  # noqa: E402

from tests.parity._torch_refs import (  # noqa: E402
    import_upstream,
    kornia_reference_laplacian,
    nchw_to_nhwc,
    nhwc_to_nchw,
    override_upstream_config,
)

pytestmark = pytest.mark.parity


def test_ssim_loss_parity() -> None:
    """Verify ``ssim_loss`` matches upstream ``SSIMLoss`` for single- and multi-channel maps."""
    loss_mod = import_upstream("loss")
    rng = np.random.default_rng(100)

    for shape in ((2, 32, 32, 1), (3, 41, 53, 1), (2, 24, 24, 3)):
        pred_nhwc = rng.uniform(0.05, 0.95, size=shape).astype(np.float32)
        gt_nhwc = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)

        pt_loss_fn = loss_mod.SSIMLoss(window_size=11, size_average=True)
        pt_val = float(
            pt_loss_fn(
                torch.from_numpy(nhwc_to_nchw(pred_nhwc)),
                torch.from_numpy(nhwc_to_nchw(gt_nhwc)),
            ).item()
        )
        jax_val = float(ssim_loss(jnp.asarray(pred_nhwc), jnp.asarray(gt_nhwc)))
        np.testing.assert_allclose(jax_val, pt_val, rtol=1e-5, atol=1e-5)
        print(f"[parity] ssim_loss {shape}: abs_diff={abs(jax_val - pt_val):.3e}")


def test_bce_with_logits_loss_parity() -> None:
    """Verify ``bce_with_logits_loss`` matches PyTorch BCEWithLogits and upstream BCELoss."""
    rng = np.random.default_rng(101)
    logits_nhwc = rng.normal(0.0, 2.0, size=(3, 48, 64, 1)).astype(np.float32)
    targets_nhwc = (rng.uniform(0.0, 1.0, size=(3, 48, 64, 1)) > 0.4).astype(np.float32)

    pt_logits = torch.from_numpy(nhwc_to_nchw(logits_nhwc))
    pt_targets = torch.from_numpy(nhwc_to_nchw(targets_nhwc))
    pt_bce_logits = float(torch_f.binary_cross_entropy_with_logits(pt_logits, pt_targets).item())
    pt_bce_probs = float(nn.BCELoss()(pt_logits.sigmoid(), pt_targets).item())

    jax_val = float(bce_with_logits_loss(jnp.asarray(logits_nhwc), jnp.asarray(targets_nhwc)))
    np.testing.assert_allclose(jax_val, pt_bce_logits, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(jax_val, pt_bce_probs, rtol=1e-5, atol=1e-5)
    print(f"[parity] bce_with_logits_loss: abs_diff={abs(jax_val - pt_bce_logits):.3e}")


def test_iou_loss_parity() -> None:
    """Verify ``iou_loss`` matches upstream ``IoULoss`` (summed) and batch-mean scaling."""
    loss_mod = import_upstream("loss")
    rng = np.random.default_rng(102)
    batch_size = 4
    pred_nhwc = rng.uniform(0.05, 0.95, size=(batch_size, 32, 40, 1)).astype(np.float32)
    gt_nhwc = (rng.uniform(0.0, 1.0, size=(batch_size, 32, 40, 1)) > 0.5).astype(np.float32)

    pt_val = float(
        loss_mod.IoULoss()(
            torch.from_numpy(nhwc_to_nchw(pred_nhwc)),
            torch.from_numpy(nhwc_to_nchw(gt_nhwc)),
        ).item()
    )
    jax_sum = float(iou_loss(jnp.asarray(pred_nhwc), jnp.asarray(gt_nhwc), reduction="sum"))
    jax_mean = float(iou_loss(jnp.asarray(pred_nhwc), jnp.asarray(gt_nhwc), reduction="mean"))

    np.testing.assert_allclose(jax_sum, pt_val, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(jax_mean, pt_val / batch_size, rtol=1e-6, atol=1e-6)
    print(f"[parity] iou_loss: abs_diff={abs(jax_sum - pt_val):.3e}")


def test_structure_loss_parity() -> None:
    """Verify ``structure_loss`` matches upstream ``StructureLoss`` on small and large grids."""
    loss_mod = import_upstream("loss")
    rng = np.random.default_rng(103)

    for hw in ((24, 24), (64, 80)):
        logits_nhwc = rng.normal(0.0, 1.5, size=(2, hw[0], hw[1], 1)).astype(np.float32)
        gt_nhwc = (rng.uniform(0.0, 1.0, size=(2, hw[0], hw[1], 1)) > 0.45).astype(np.float32)

        pt_val = float(
            loss_mod.StructureLoss()(
                torch.from_numpy(nhwc_to_nchw(logits_nhwc)),
                torch.from_numpy(nhwc_to_nchw(gt_nhwc)),
            ).item()
        )
        jax_val = float(structure_loss(jnp.asarray(logits_nhwc), jnp.asarray(gt_nhwc)))
        np.testing.assert_allclose(jax_val, pt_val, rtol=1e-5, atol=1e-5)
        print(f"[parity] structure_loss {hw}: abs_diff={abs(jax_val - pt_val):.3e}")


def test_aux_pixel_losses_parity() -> None:
    """Verify ``contour_loss``, ``thr_reg_loss``, ``mae_loss``, and ``mse_loss`` vs upstream."""
    loss_mod = import_upstream("loss")
    rng = np.random.default_rng(104)
    pred_nhwc = rng.uniform(0.05, 0.95, size=(2, 32, 32, 1)).astype(np.float32)
    gt_nhwc = (rng.uniform(0.0, 1.0, size=(2, 32, 32, 1)) > 0.5).astype(np.float32)

    pt_pred = torch.from_numpy(nhwc_to_nchw(pred_nhwc))
    pt_gt = torch.from_numpy(nhwc_to_nchw(gt_nhwc))
    jax_pred = jnp.asarray(pred_nhwc)
    jax_gt = jnp.asarray(gt_nhwc)

    np.testing.assert_allclose(
        float(contour_loss(jax_pred, jax_gt)),
        float(loss_mod.ContourLoss()(pt_pred, pt_gt).item()),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        float(thr_reg_loss(jax_pred)),
        float(loss_mod.ThrReg_loss()(pt_pred).item()),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(mae_loss(jax_pred, jax_gt)),
        float(nn.L1Loss()(pt_pred, pt_gt).item()),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(mse_loss(jax_pred, jax_gt)),
        float(nn.MSELoss()(pt_pred, pt_gt).item()),
        rtol=1e-6,
        atol=1e-6,
    )


def test_laplacian_edge_map_parity() -> None:
    """Verify ``laplacian_edge_map`` matches the exact Kornia 5x5 reflect-padded formula."""
    rng = np.random.default_rng(105)
    rgb_nhwc = rng.normal(0.0, 1.0, size=(2, 32, 40, 3)).astype(np.float32)
    rgb_nchw = torch.from_numpy(nhwc_to_nchw(rgb_nhwc))

    # 1. RGB -> grayscale mean -> Kornia 5x5 normalized Laplacian (exact BiRefNet GDT path).
    pt_gray = torch.mean(rgb_nchw, dim=1, keepdim=True)
    pt_lap = nchw_to_nhwc(
        kornia_reference_laplacian(pt_gray, kernel_size=5, normalized=True).numpy()
    )
    jax_lap = np.asarray(
        laplacian_edge_map(
            jnp.asarray(rgb_nhwc), kernel_size=5, normalized=True, reduce_channels=True
        )
    )
    np.testing.assert_allclose(jax_lap, pt_lap, rtol=1e-6, atol=1e-6)
    lap_diff = float(np.max(np.abs(jax_lap - pt_lap)))
    print(f"[parity] laplacian_edge_map(k=5): max_abs_diff={lap_diff:.3e}")

    # 2. Multi-channel unnormalized 5x5 Laplacian (reduce_channels=False).
    pt_lap_rgb = nchw_to_nhwc(
        kornia_reference_laplacian(rgb_nchw, kernel_size=5, normalized=False).numpy()
    )
    jax_lap_rgb = np.asarray(
        laplacian_edge_map(
            jnp.asarray(rgb_nhwc), kernel_size=5, normalized=False, reduce_channels=False
        )
    )
    np.testing.assert_allclose(jax_lap_rgb, pt_lap_rgb, rtol=1e-5, atol=1e-5)

    # 3. Verify explicit Kornia 5x5 stencil at an interior pixel (center=-24/48, off-center=+1/48).
    impulse = np.zeros((1, 11, 11, 1), dtype=np.float32)
    impulse[0, 5, 5, 0] = 1.0
    resp = np.asarray(laplacian_edge_map(jnp.asarray(impulse), kernel_size=5, normalized=True))
    np.testing.assert_allclose(resp[0, 5, 5, 0], -24.0 / 48.0, atol=1e-7)
    np.testing.assert_allclose(resp[0, 3:8, 3:8, 0].sum(), 0.0, atol=1e-7)
    assert np.isclose(resp[0, 3, 3, 0], 1.0 / 48.0, atol=1e-7)


def test_compute_birefnet_loss_parity() -> None:
    """Verify ``compute_birefnet_loss`` matches upstream ``PixLoss`` + GDT BCE loss."""
    loss_mod = import_upstream("loss")
    rng = np.random.default_rng(106)
    batch_size = 2

    # 4 multi-scale decoder logit maps matching BiRefNet training supervision (H/32..H)
    preds_nhwc = [
        rng.normal(0.0, 1.5, size=(batch_size, 4, 4, 1)).astype(np.float32),
        rng.normal(0.0, 1.5, size=(batch_size, 8, 8, 1)).astype(np.float32),
        rng.normal(0.0, 1.5, size=(batch_size, 16, 16, 1)).astype(np.float32),
        rng.normal(0.0, 1.5, size=(batch_size, 64, 64, 1)).astype(np.float32),
    ]
    gt_nhwc = (rng.uniform(0.0, 1.0, size=(batch_size, 64, 64, 1)) > 0.4).astype(np.float32)

    gdt_preds_nhwc = [
        rng.normal(0.0, 1.0, size=(batch_size, 4, 4, 1)).astype(np.float32),
        rng.normal(0.0, 1.0, size=(batch_size, 8, 8, 1)).astype(np.float32),
        rng.normal(0.0, 1.0, size=(batch_size, 16, 16, 1)).astype(np.float32),
    ]
    gdt_labels_nhwc = [
        rng.normal(0.0, 1.0, size=(batch_size, 64, 64, 1)).astype(np.float32) for _ in range(3)
    ]

    pt_preds = [torch.from_numpy(nhwc_to_nchw(p)) for p in preds_nhwc]
    pt_gt = torch.from_numpy(nhwc_to_nchw(gt_nhwc))
    pt_gdt_preds = [torch.from_numpy(nhwc_to_nchw(p)) for p in gdt_preds_nhwc]
    pt_gdt_labels = [torch.from_numpy(nhwc_to_nchw(t)) for t in gdt_labels_nhwc]

    lambdas = {
        "bce": 30.0,
        "iou": 0.5,
        "iou_patch": 0.0,
        "mae": 100.0,
        "mse": 0.0,
        "triplet": 0.0,
        "reg": 0.0,
        "ssim": 10.0,
        "cnt": 0.0,
        "structure": 0.0,
    }
    with override_upstream_config(lambdas_pix_last=lambdas):
        pt_pix_loss = loss_mod.PixLoss()
        pt_loss_pix, pt_loss_dict = pt_pix_loss(pt_preds, pt_gt, pix_loss_lambda=1.0)

    # Upstream train.py GDT loss loop
    criterion_gdt = nn.BCELoss()
    pt_loss_gdt = torch.tensor(0.0)
    for gp, gl in zip(pt_gdt_preds, pt_gdt_labels, strict=True):
        gp_up = torch_f.interpolate(
            gp, size=gl.shape[2:], mode="bilinear", align_corners=True
        ).sigmoid()
        pt_loss_gdt = pt_loss_gdt + criterion_gdt(gp_up, gl.sigmoid())
    pt_total = float((pt_loss_pix + pt_loss_gdt).item())

    cfg = PixLossConfig(
        bce=30.0,
        iou=0.5,
        ssim=10.0,
        mae=100.0,
        gdt_weight=1.0,
        iou_reduction="sum",
    )
    jax_total, jax_breakdown = compute_birefnet_loss(
        [jnp.asarray(p) for p in preds_nhwc],
        jnp.asarray(gt_nhwc),
        gdt_preds=[jnp.asarray(p) for p in gdt_preds_nhwc],
        gdt_labels=[jnp.asarray(t) for t in gdt_labels_nhwc],
        config=cfg,
    )

    np.testing.assert_allclose(float(jax_total), pt_total, rtol=1e-5, atol=1e-4)
    print(
        f"[parity] compute_birefnet_loss: total_abs_diff={abs(float(jax_total) - pt_total):.3e}, "
        f"pix_abs_diff={abs(float(jax_breakdown['loss_pix']) - float(pt_loss_pix.item())):.3e}, "
        f"gdt_abs_diff={abs(float(jax_breakdown['loss_gdt']) - float(pt_loss_gdt.item())):.3e}"
    )
    np.testing.assert_allclose(
        float(jax_breakdown["loss_pix"]), float(pt_loss_pix.item()), rtol=1e-5, atol=1e-4
    )
    np.testing.assert_allclose(
        float(jax_breakdown["loss_gdt"]), float(pt_loss_gdt.item()), rtol=1e-5, atol=1e-5
    )
    for key in ("bce", "iou", "ssim", "mae"):
        np.testing.assert_allclose(
            float(jax_breakdown[key]),
            float(pt_loss_dict[key]),
            rtol=1e-5,
            atol=1e-4,
            err_msg=f"Breakdown mismatch for '{key}'",
        )
