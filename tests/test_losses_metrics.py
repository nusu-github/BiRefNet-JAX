"""Behavioral, gradient, invariant, and metric accuracy tests for ``birefnet_jax.losses``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birefnet_jax.losses import (
    PixLossConfig,
    SegmentationMetrics,
    bce_with_logits_loss,
    compute_birefnet_loss,
    contour_loss,
    e_measure,
    evaluate_mask_pair,
    f_measure,
    gdt_loss,
    iou_loss,
    iou_metric,
    laplacian_edge_map,
    mae_loss,
    mae_metric,
    mse_loss,
    s_measure,
    ssim_loss,
    structure_loss,
    thr_reg_loss,
)


def _make_rectangle_mask(h: int = 32, w: int = 32) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.float32)
    mask[8:24, 10:26] = 1.0
    return mask


def test_pixel_losses_perfect_vs_degraded_ordering() -> None:
    target = jnp.asarray(_make_rectangle_mask(32, 32))[None, :, :, None]
    target = jnp.repeat(target, 2, axis=0)

    perfect_logits = jnp.where(target > 0.5, 20.0, -20.0)
    mild_logits = jnp.where(target > 0.5, 2.0, -2.0)
    inverted_logits = -perfect_logits

    perfect_probs = target
    mild_probs = jax.nn.sigmoid(mild_logits)
    inverted_probs = 1.0 - target

    assert float(bce_with_logits_loss(perfect_logits, target)) < 1e-6
    assert (
        float(bce_with_logits_loss(perfect_logits, target))
        < float(bce_with_logits_loss(mild_logits, target))
        < float(bce_with_logits_loss(inverted_logits, target))
    )

    assert float(iou_loss(perfect_probs, target)) < 1e-6
    assert (
        float(iou_loss(perfect_probs, target))
        < float(iou_loss(mild_probs, target))
        < float(iou_loss(inverted_probs, target))
    )

    # Empty mask IoU must remain finite and zero when prediction is also empty.
    zeros = jnp.zeros_like(target)
    assert float(iou_loss(zeros, zeros)) == pytest.approx(0.0, abs=1e-6)
    assert float(iou_loss(mild_probs, target, reduction="sum")) == pytest.approx(
        2.0 * float(iou_loss(mild_probs, target, reduction="mean")),
        rel=1e-5,
    )

    assert float(mae_loss(perfect_probs, target)) == pytest.approx(0.0, abs=1e-7)
    assert float(mae_loss(inverted_probs, target)) == pytest.approx(1.0, abs=1e-6)
    assert float(mse_loss(perfect_probs, target)) == pytest.approx(0.0, abs=1e-7)
    assert float(mse_loss(inverted_probs, target)) == pytest.approx(1.0, abs=1e-6)

    assert float(thr_reg_loss(perfect_probs)) == pytest.approx(0.0, abs=1e-7)
    assert float(thr_reg_loss(jnp.full_like(target, 0.5))) == pytest.approx(0.5, abs=1e-6)

    assert float(ssim_loss(perfect_probs, target)) == pytest.approx(0.0, abs=1e-6)
    assert (
        float(ssim_loss(perfect_probs, target))
        < float(ssim_loss(mild_probs, target))
        < float(ssim_loss(inverted_probs, target))
    )
    assert 0.0 <= float(ssim_loss(inverted_probs, target)) <= 1.0

    assert float(structure_loss(perfect_logits, target)) < 1e-4
    assert (
        float(structure_loss(perfect_logits, target))
        < float(structure_loss(mild_logits, target))
        < float(structure_loss(inverted_logits, target))
    )

    assert float(contour_loss(perfect_probs, target)) < float(contour_loss(inverted_probs, target))


def test_ssim_loss_matches_2d_gaussian_reference_and_jit_grad() -> None:
    key1, key2 = jax.random.split(jax.random.key(11))
    preds = jax.random.uniform(key1, (2, 24, 24, 1), dtype=jnp.float32)
    targets = jax.random.uniform(key2, (2, 24, 24, 1), dtype=jnp.float32)

    # Independent 2D non-separable Gaussian reference matching upstream SSIMLoss.
    coords = np.arange(11, dtype=np.float32) - 5.0
    g1d = np.exp(-(coords**2) / (2.0 * 1.5**2))
    g1d /= g1d.sum()
    g2d = np.outer(g1d, g1d)[:, :, None, None]
    kernel = jnp.asarray(g2d)

    def conv2d(arr: jax.Array) -> jax.Array:
        return jax.lax.conv_general_dilated(
            arr,
            kernel,
            window_strides=(1, 1),
            padding=((5, 5), (5, 5)),
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )

    mu1, mu2 = conv2d(preds), conv2d(targets)
    s1 = conv2d(preds * preds) - mu1 * mu1
    s2 = conv2d(targets * targets) - mu2 * mu2
    s12 = conv2d(preds * targets) - mu1 * mu2
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)) / (
        (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
    )
    expected = float(1.0 - (1.0 + jnp.mean(ssim_map)) / 2.0)

    jitted_val, grad = jax.jit(jax.value_and_grad(ssim_loss))(preds, targets)
    assert float(jitted_val) == pytest.approx(expected, abs=1e-6)
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(jnp.linalg.norm(grad)) > 0.0


def test_structure_loss_penalizes_boundary_errors_more_than_interior() -> None:
    target = jnp.zeros((1, 64, 64, 1), dtype=jnp.float32)
    target = target.at[:, 16:48, 16:48, :].set(1.0)
    base_logits = jnp.where(target > 0.5, 6.0, -6.0)

    # Corrupt an equal 4x4 patch at the boundary vs deep inside the foreground interior.
    interior_err = base_logits.at[:, 30:34, 30:34, :].set(-6.0)
    boundary_err = base_logits.at[:, 16:20, 30:34, :].set(-6.0)

    loss_interior = float(structure_loss(interior_err, target))
    loss_boundary = float(structure_loss(boundary_err, target))
    assert loss_boundary > loss_interior


def test_laplacian_edge_map_exact_kornia_stencil_and_invariants() -> None:
    # Constant tensor must map to exact zero everywhere (including borders via reflect pad).
    const_rgb = jnp.full((2, 16, 16, 3), 0.37, dtype=jnp.float32)
    const_edge = jax.jit(laplacian_edge_map)(const_rgb)
    assert const_edge.shape == (2, 16, 16, 1)
    np.testing.assert_allclose(np.asarray(const_edge), 0.0, atol=1e-6)

    # Impulse response at center must recover the exact L1-normalized 5x5 Kornia Laplacian kernel.
    impulse = jnp.zeros((1, 15, 15, 1), dtype=jnp.float32).at[0, 7, 7, 0].set(1.0)
    response = np.asarray(laplacian_edge_map(impulse, kernel_size=5, normalized=True))[0, :, :, 0]
    expected_patch = np.full((5, 5), 1.0 / 48.0, dtype=np.float32)
    expected_patch[2, 2] = -24.0 / 48.0
    np.testing.assert_allclose(response[5:10, 5:10], expected_patch, atol=1e-6)
    outside = response.copy()
    outside[5:10, 5:10] = 0.0
    np.testing.assert_allclose(outside, 0.0, atol=1e-7)

    # Channel preservation when reduce_channels=False.
    rgb_edges = laplacian_edge_map(const_rgb, reduce_channels=False)
    assert rgb_edges.shape == (2, 16, 16, 3)


def test_compute_birefnet_loss_multiscale_jit_vmap_and_grad_descent() -> None:
    key = jax.random.key(42)
    keys = jax.random.split(key, 8)
    target = jnp.asarray(_make_rectangle_mask(32, 32))[None, :, :, None]
    target = jnp.repeat(target, 2, axis=0)

    preds = (
        jax.random.normal(keys[0], (2, 4, 4, 1)),
        jax.random.normal(keys[1], (2, 8, 8, 1)),
        jax.random.normal(keys[2], (2, 16, 16, 1)),
        jax.random.normal(keys[3], (2, 32, 32, 1)),
    )
    gdt_gt = laplacian_edge_map(target, kernel_size=5)
    gdt_preds = (
        jax.random.normal(keys[4], (2, 4, 4, 1)),
        jax.random.normal(keys[5], (2, 8, 8, 1)),
    )
    gdt_labels = (gdt_gt * 1.5, gdt_gt * 0.5)
    cls_logits = (jax.random.normal(keys[6], (2, 10)),)
    cls_targets = jnp.array([3, 7], dtype=jnp.int32)

    cfg = PixLossConfig(
        bce=30.0,
        iou=0.5,
        ssim=10.0,
        mae=2.0,
        mse=1.0,
        reg=0.5,
        cnt=0.2,
        structure=1.0,
        gdt_weight=1.0,
        cls_weight=5.0,
    )

    @jax.jit
    def loss_fn(
        p: tuple[jax.Array, ...],
        gp: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        return compute_birefnet_loss(
            p,
            target,
            gdt_preds=gp,
            gdt_labels=gdt_labels,
            cls_logits=cls_logits,
            cls_targets=cls_targets,
            config=cfg,
        )

    (loss_val, breakdown), (grads_p, grads_g) = jax.value_and_grad(
        loss_fn,
        argnums=(0, 1),
        has_aux=True,
    )(preds, gdt_preds)

    assert bool(jnp.isfinite(loss_val))
    assert float(loss_val) > 0.0
    for expected_key in (
        "bce",
        "iou",
        "ssim",
        "mae",
        "mse",
        "reg",
        "cnt",
        "structure",
        "loss_pix",
        "loss_gdt",
        "loss_cls",
        "total_loss",
    ):
        assert expected_key in breakdown
        assert bool(jnp.isfinite(breakdown[expected_key]))

    for g in (*grads_p, *grads_g):
        assert bool(jnp.all(jnp.isfinite(g)))
        assert float(jnp.linalg.norm(g)) > 0.0

    # One gradient descent step on logits must strictly reduce the loss.
    step_size = 5e-3
    updated_preds = tuple(p - step_size * g for p, g in zip(preds, grads_p, strict=True))
    updated_gdt = tuple(p - step_size * g for p, g in zip(gdt_preds, grads_g, strict=True))
    next_loss, _ = loss_fn(updated_preds, updated_gdt)
    assert float(next_loss) < float(loss_val)

    # Verify vmap compatibility over a leading axis of independent tasks.
    single_target = target[:1]
    batched_preds = jax.random.normal(keys[7], (3, 1, 16, 16, 1))
    batched_targets = jnp.broadcast_to(single_target[None, ...], (3, 1, 32, 32, 1))
    vmapped_losses, _ = jax.vmap(
        lambda p, t: compute_birefnet_loss(p, t, config=PixLossConfig.dis5k())
    )(batched_preds, batched_targets)
    assert vmapped_losses.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(vmapped_losses)))


def test_mixed_precision_and_gdt_empty_or_mismatched() -> None:
    target = jnp.asarray(_make_rectangle_mask(16, 16))[None, :, :, None]
    logits_bf16 = jnp.where(target > 0.5, 3.0, -3.0).astype(jnp.bfloat16)
    loss, breakdown = compute_birefnet_loss(logits_bf16, target.astype(jnp.float16))
    assert loss.dtype == jnp.float32
    assert bool(jnp.isfinite(loss))
    assert breakdown["total_loss"].dtype == jnp.float32

    assert float(gdt_loss((), ())) == 0.0
    with pytest.raises(ValueError, match="same length"):
        gdt_loss((logits_bf16,), ())
    with pytest.raises(ValueError, match="at least one"):
        compute_birefnet_loss((), target)


def test_metrics_perfect_analytical_and_monotonic_degradation() -> None:
    gt = _make_rectangle_mask(40, 40)

    # Perfect prediction (float [0, 1] and uint8 [0, 255] with HxWx1 shape).
    perfect_metrics = evaluate_mask_pair(gt, gt)
    assert isinstance(perfect_metrics, SegmentationMetrics)
    assert perfect_metrics.mae == pytest.approx(0.0, abs=1e-7)
    assert perfect_metrics.iou == pytest.approx(1.0, abs=1e-7)
    assert perfect_metrics.s_measure == pytest.approx(1.0, abs=1e-6)
    assert perfect_metrics.max_f == pytest.approx(1.0, abs=1e-6)
    assert perfect_metrics.weighted_f == pytest.approx(1.0, abs=1e-6)
    assert perfect_metrics.max_e == pytest.approx(1.0, abs=1e-6)
    assert perfect_metrics.adaptive_e == pytest.approx(1.0, abs=1e-6)

    gt_u8 = (gt * 255).astype(np.uint8)[..., None]
    u8_metrics = evaluate_mask_pair(gt_u8, gt_u8)
    assert u8_metrics.mae == pytest.approx(0.0, abs=1e-7)
    assert u8_metrics.s_measure == pytest.approx(1.0, abs=1e-6)

    # Analytical IoU / MAE check: 10x10 square shifted by 5 pixels -> intersection=50, union=150.
    rect_a = np.zeros((30, 30), dtype=np.float32)
    rect_b = np.zeros((30, 30), dtype=np.float32)
    rect_a[10:20, 10:20] = 1.0
    rect_b[10:20, 15:25] = 1.0
    assert iou_metric(rect_b, rect_a) == pytest.approx(50.0 / 150.0, abs=1e-6)
    assert mae_metric(rect_b, rect_a) == pytest.approx(100.0 / 900.0, abs=1e-6)

    # Monotonic degradation across quality levels: perfect > mild > heavy > inverted.
    mild = np.clip(gt * 0.8 + 0.1, 0.0, 1.0)
    heavy = np.clip(gt * 0.3 + 0.35, 0.0, 1.0)
    # Also introduce spatial shift into heavy so binary IoU/F/E degrade strictly.
    heavy_shifted = np.roll(heavy, shift=6, axis=1)
    inverted = 1.0 - gt

    m_perf = evaluate_mask_pair(gt, gt)
    m_mild = evaluate_mask_pair(mild, gt)
    m_heavy = evaluate_mask_pair(heavy_shifted, gt)
    m_inv = evaluate_mask_pair(inverted, gt)

    assert m_perf.mae < m_mild.mae < m_heavy.mae < m_inv.mae
    assert m_perf.s_measure > m_mild.s_measure > m_heavy.s_measure > m_inv.s_measure
    assert m_perf.weighted_f > m_mild.weighted_f > m_heavy.weighted_f > m_inv.weighted_f
    assert m_perf.mean_e > m_mild.mean_e > m_heavy.mean_e > m_inv.mean_e
    assert m_perf.iou >= m_mild.iou > m_heavy.iou > m_inv.iou


def test_weighted_f_penalizes_distant_false_positives_more_than_nearby() -> None:
    gt = np.zeros((64, 64), dtype=np.float32)
    gt[24:40, 24:40] = 1.0

    pred_near_fp = gt.copy()
    pred_near_fp[24:28, 40:44] = 1.0  # Adjacent to foreground boundary

    pred_far_fp = gt.copy()
    pred_far_fp[0:4, 0:4] = 1.0  # Far from foreground boundary

    wf_near = f_measure(pred_near_fp, gt).weighted_f
    wf_far = f_measure(pred_far_fp, gt).weighted_f
    assert wf_near > wf_far


def test_metrics_degenerate_masks_stay_finite_and_bounded() -> None:
    zeros = np.zeros((16, 16), dtype=np.float32)
    ones = np.ones((16, 16), dtype=np.float32)
    single_px = np.zeros((16, 16), dtype=np.float32)
    single_px[8, 8] = 1.0

    for pred, gt in (
        (zeros, zeros),
        (ones, ones),
        (zeros, ones),
        (ones, zeros),
        (single_px, single_px),
    ):
        res = evaluate_mask_pair(pred, gt)
        for val in (
            res.mae,
            res.s_measure,
            res.max_f,
            res.mean_f,
            res.adaptive_f,
            res.weighted_f,
            res.max_e,
            res.mean_e,
            res.adaptive_e,
            res.iou,
        ):
            assert np.isfinite(val)
            assert 0.0 <= val <= 1.0 + 1e-6

    assert s_measure(zeros, zeros) == pytest.approx(1.0)
    assert s_measure(ones, ones) == pytest.approx(1.0)
    assert e_measure(ones, ones).max_e == pytest.approx(1.0)
