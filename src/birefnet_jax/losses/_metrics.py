"""Standard DIS, SOD, and Matting segmentation evaluation metrics."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import convolve, distance_transform_edt

_EPS: float = float(np.spacing(1))


@dataclass(frozen=True, slots=True)
class FMeasureResult:
    """Threshold-curve, adaptive, and spatially weighted F-measure scores."""

    max_f: float
    mean_f: float
    adaptive_f: float
    weighted_f: float


@dataclass(frozen=True, slots=True)
class EMeasureResult:
    """Threshold-curve and adaptive Enhanced-Alignment (E-measure) scores."""

    max_e: float
    mean_e: float
    adaptive_e: float


@dataclass(frozen=True, slots=True)
class SegmentationMetrics:
    """Summary of DIS/SOD/Matting metrics for a single prediction/ground-truth mask pair."""

    mae: float
    s_measure: float
    max_f: float
    mean_f: float
    adaptive_f: float
    weighted_f: float
    max_e: float
    mean_e: float
    adaptive_e: float
    iou: float


def _prepare_mask_pair(
    pred: ArrayLike,
    gt: ArrayLike,
    *,
    normalize_pred: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and convert prediction and ground-truth masks into 2D float64 / bool arrays.

    Accepts 2D ``(H, W)`` or singleton-channel 3D ``(H, W, 1)`` arrays in either ``[0, 1]`` float
    or ``[0, 255]`` integer/float range.

    Returns:
        Tuple ``(pred_f64, gt_f64, gt_bin)`` where ``pred_f64`` and ``gt_f64`` are clipped to
        ``[0, 1]`` and ``gt_bin`` is a boolean foreground mask.
    """
    pred_arr = np.asarray(pred)
    gt_arr = np.asarray(gt)

    if pred_arr.ndim == 3 and pred_arr.shape[-1] == 1:
        pred_arr = pred_arr[..., 0]
    if gt_arr.ndim == 3 and gt_arr.shape[-1] == 1:
        gt_arr = gt_arr[..., 0]
    if pred_arr.ndim != 2 or gt_arr.ndim != 2:
        msg = f"Expected 2D masks (or HxWx1), got pred={pred_arr.shape}, gt={gt_arr.shape}."
        raise ValueError(msg)
    if pred_arr.shape != gt_arr.shape:
        msg = f"Mask shapes must match, got pred={pred_arr.shape}, gt={gt_arr.shape}."
        raise ValueError(msg)

    pred_is_u8 = pred_arr.dtype == np.uint8 or float(np.max(pred_arr)) > 1.0
    gt_is_u8 = gt_arr.dtype == np.uint8 or float(np.max(gt_arr)) > 1.0

    pred_f64 = pred_arr.astype(np.float64) / 255.0 if pred_is_u8 else pred_arr.astype(np.float64)
    gt_f64 = gt_arr.astype(np.float64) / 255.0 if gt_is_u8 else gt_arr.astype(np.float64)

    pred_f64 = np.clip(pred_f64, 0.0, 1.0)
    gt_f64 = np.clip(gt_f64, 0.0, 1.0)

    if normalize_pred:
        p_min = float(pred_f64.min())
        p_max = float(pred_f64.max())
        if p_max != p_min:
            pred_f64 = (pred_f64 - p_min) / (p_max - p_min)

    gt_bin = gt_arr > 128 if gt_is_u8 else gt_f64 > 0.5
    return pred_f64, gt_f64, gt_bin


def mae_metric(pred: ArrayLike, gt: ArrayLike) -> float:
    """Mean Absolute Error (MAE) between predicted and ground-truth masks in ``[0, 1]``.

    Args:
        pred: Predicted mask of shape ``(H, W)`` or ``(H, W, 1)``.
        gt: Ground-truth mask of matching shape.

    Returns:
        Scalar MAE in ``[0, 1]`` (lower is better).
    """
    pred_f64, gt_f64, _ = _prepare_mask_pair(pred, gt)
    return float(np.mean(np.abs(pred_f64 - gt_f64)))


def iou_metric(pred: ArrayLike, gt: ArrayLike, *, threshold: float = 0.5) -> float:
    """Binary Intersection-over-Union (Jaccard index) at ``threshold``.

    Args:
        pred: Predicted mask of shape ``(H, W)`` or ``(H, W, 1)``.
        gt: Ground-truth mask of matching shape.
        threshold: Foreground binarization threshold for ``pred`` in ``[0, 1]``.

    Returns:
        Scalar IoU in ``[0, 1]`` (higher is better; ``1.0`` when both masks are empty).
    """
    pred_f64, _, gt_bin = _prepare_mask_pair(pred, gt)
    pred_bin = pred_f64 >= threshold
    intersection = int(np.count_nonzero(pred_bin & gt_bin))
    union = int(np.count_nonzero(pred_bin | gt_bin))
    if union == 0:
        return 1.0
    return float(intersection / union)


def _s_object(part: np.ndarray, mask: np.ndarray) -> float:
    vals = part[mask]
    if vals.size == 0:
        return 0.0
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return float(2.0 * mean_val / (mean_val * mean_val + 1.0 + std_val + _EPS))


def _region_ssim(pred_q: np.ndarray, gt_q: np.ndarray) -> float:
    n = pred_q.size
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0 if float(pred_q.flat[0]) == float(gt_q.flat[0]) else 0.0

    x = float(np.mean(pred_q))
    y = float(np.mean(gt_q))
    dx = pred_q - x
    dy = gt_q - y
    sigma_x = float(np.sum(dx * dx) / (n - 1))
    sigma_y = float(np.sum(dy * dy) / (n - 1))
    sigma_xy = float(np.sum(dx * dy) / (n - 1))

    alpha_num = 4.0 * x * y * sigma_xy
    beta_den = (x * x + y * y) * (sigma_x + sigma_y)
    if alpha_num != 0.0:
        return float(alpha_num / (beta_den + _EPS))
    if beta_den == 0.0:
        return 1.0
    return 0.0


def s_measure(
    pred: ArrayLike,
    gt: ArrayLike,
    *,
    alpha: float = 0.5,
    normalize_pred: bool = False,
) -> float:
    """Structure-measure (``S_alpha``) combining object-aware and region-aware similarity.

    Follows Fan et al. (ICCV 2017) as implemented in BiRefNet's evaluation suite.

    Args:
        pred: Predicted mask of shape ``(H, W)`` or ``(H, W, 1)``.
        gt: Ground-truth mask of matching shape.
        alpha: Weight balancing object similarity against region similarity (default ``0.5``).
        normalize_pred: Whether to min-max normalize ``pred`` before scoring.

    Returns:
        Scalar S-measure in ``[0, 1]`` (higher is better).
    """
    pred_f64, _, gt_bin = _prepare_mask_pair(pred, gt, normalize_pred=normalize_pred)
    y = float(np.mean(gt_bin))
    if y == 0.0:
        return float(1.0 - np.mean(pred_f64))
    if y == 1.0:
        return float(np.mean(pred_f64))

    fg = pred_f64 * gt_bin
    bg = (1.0 - pred_f64) * (~gt_bin)
    s_obj = y * _s_object(fg, gt_bin) + (1.0 - y) * _s_object(bg, ~gt_bin)

    h, w = gt_bin.shape
    coords = np.argwhere(gt_bin)
    mean_yx = np.round(coords.mean(axis=0))
    cx = min(max(int(mean_yx[1]) + 1, 1), w)
    cy = min(max(int(mean_yx[0]) + 1, 1), h)

    area = float(h * w)
    w1 = (cx * cy) / area
    w2 = (cy * (w - cx)) / area
    w3 = ((h - cy) * cx) / area
    w4 = 1.0 - w1 - w2 - w3

    gt_f = gt_bin.astype(np.float64)
    quadrants = (
        (w1, pred_f64[0:cy, 0:cx], gt_f[0:cy, 0:cx]),
        (w2, pred_f64[0:cy, cx:w], gt_f[0:cy, cx:w]),
        (w3, pred_f64[cy:h, 0:cx], gt_f[cy:h, 0:cx]),
        (w4, pred_f64[cy:h, cx:w], gt_f[cy:h, cx:w]),
    )
    s_reg = sum(weight * _region_ssim(pq, gq) for weight, pq, gq in quadrants if weight > 0.0)
    return float(max(0.0, alpha * s_obj + (1.0 - alpha) * s_reg))


def _gaussian_kernel_2d(shape: tuple[int, int] = (7, 7), sigma: float = 5.0) -> np.ndarray:
    """2D Gaussian kernel matching MATLAB ``fspecial('gaussian', shape, sigma)``."""
    m = (shape[0] - 1) / 2.0
    n = (shape[1] - 1) / 2.0
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    h = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0.0
    total = float(h.sum())
    if total != 0.0:
        h /= total
    return h


def _weighted_f_measure(pred_f64: np.ndarray, gt_bin: np.ndarray, beta_sq: float) -> float:
    if not np.any(gt_bin):
        return 0.0

    edt_result = distance_transform_edt(~gt_bin, return_indices=True)
    if edt_result is None:
        msg = "distance_transform_edt unexpectedly returned None."
        raise RuntimeError(msg)
    dist = np.asarray(edt_result[0], dtype=np.float64)
    idx_t = np.asarray(edt_result[1], dtype=np.intp)

    err = np.abs(pred_f64 - gt_bin.astype(np.float64))
    err_t = err.copy()
    bg_mask = ~gt_bin
    err_t[bg_mask] = err_t[idx_t[0][bg_mask], idx_t[1][bg_mask]]

    kernel = _gaussian_kernel_2d((7, 7), sigma=5.0)
    err_a = convolve(err_t, weights=kernel, mode="constant", cval=0.0)
    min_err = np.where(gt_bin & (err_a < err), err_a, err)

    importance = np.where(bg_mask, 2.0 - np.exp(np.log(0.5) / 5.0 * dist), 1.0)
    weighted_err = min_err * importance

    tp_w = float(np.sum(gt_bin) - np.sum(weighted_err[gt_bin]))
    fp_w = float(np.sum(weighted_err[bg_mask]))
    recall = float(1.0 - np.mean(weighted_err[gt_bin]))
    precision = float(tp_w / (tp_w + fp_w + _EPS))
    return float((1.0 + beta_sq) * recall * precision / (recall + beta_sq * precision + _EPS))


def f_measure(
    pred: ArrayLike,
    gt: ArrayLike,
    *,
    beta_sq: float = 0.3,
    weighted_beta_sq: float = 1.0,
    normalize_pred: bool = False,
) -> FMeasureResult:
    """Compute max, mean, adaptive, and spatially weighted ``F_beta`` metrics.

    Uses ``F_beta = (1 + beta_sq) * P * R / (beta_sq * P + R)`` evaluated across all 256 uint8
    thresholds, at the adaptive threshold ``min(2 * mean(pred), 1.0)``, and via Margolin et al.
    (CVPR 2014) distance-weighted F-measure.

    Args:
        pred: Predicted mask of shape ``(H, W)`` or ``(H, W, 1)``.
        gt: Ground-truth mask of matching shape.
        beta_sq: Squared beta factor for threshold/adaptive F-measure (default ``0.3``).
        weighted_beta_sq: Squared beta factor for weighted F-measure (default ``1.0``).
        normalize_pred: Whether to min-max normalize ``pred`` before scoring.

    Returns:
        :class:`FMeasureResult` with ``max_f``, ``mean_f``, ``adaptive_f``, and ``weighted_f``.
    """
    pred_f64, _, gt_bin = _prepare_mask_pair(pred, gt, normalize_pred=normalize_pred)

    adaptive_thr = min(2.0 * float(np.mean(pred_f64)), 1.0)
    bin_pred = pred_f64 >= adaptive_thr
    area_inter = int(np.count_nonzero(bin_pred & gt_bin))
    if area_inter == 0:
        adaptive_f = 0.0
    else:
        pre = area_inter / float(np.count_nonzero(bin_pred))
        rec = area_inter / float(np.count_nonzero(gt_bin))
        adaptive_f = float((1.0 + beta_sq) * pre * rec / (beta_sq * pre + rec))

    pred_u8 = np.rint(pred_f64 * 255.0).astype(np.uint8)
    bins = np.arange(257, dtype=np.int64)
    fg_hist, _ = np.histogram(pred_u8[gt_bin], bins=bins)
    bg_hist, _ = np.histogram(pred_u8[~gt_bin], bins=bins)
    fg_cumsum = np.cumsum(np.flip(fg_hist), axis=0)
    bg_cumsum = np.cumsum(np.flip(bg_hist), axis=0)

    tps = fg_cumsum.astype(np.float64)
    positives = (fg_cumsum + bg_cumsum).astype(np.float64)
    positives = np.where(positives == 0.0, 1.0, positives)
    total_gt = float(max(int(np.count_nonzero(gt_bin)), 1))

    precisions = tps / positives
    recalls = tps / total_gt
    numerator = (1.0 + beta_sq) * precisions * recalls
    denominator = np.where(numerator == 0.0, 1.0, beta_sq * precisions + recalls)
    curve = numerator / denominator

    weighted_f = _weighted_f_measure(pred_f64, gt_bin, weighted_beta_sq)
    return FMeasureResult(
        max_f=float(np.max(curve)),
        mean_f=float(np.mean(curve)),
        adaptive_f=adaptive_f,
        weighted_f=weighted_f,
    )


def _enhanced_alignment_sum(
    fg_fg: np.ndarray | float,
    fg_bg: np.ndarray | float,
    pred_fg: np.ndarray | float,
    pred_bg: np.ndarray | float,
    gt_fg_numel: int,
    gt_size: int,
) -> np.ndarray | float:
    if gt_fg_numel == 0:
        return pred_bg
    if gt_fg_numel == gt_size:
        return pred_fg

    bg_fg = gt_fg_numel - fg_fg
    bg_bg = pred_bg - bg_fg

    mean_pred = pred_fg / float(gt_size)
    mean_gt = float(gt_fg_numel) / float(gt_size)

    dm_pred_fg = 1.0 - mean_pred
    dm_pred_bg = -mean_pred
    dm_gt_fg = 1.0 - mean_gt
    dm_gt_bg = -mean_gt

    parts = (
        (fg_fg, dm_pred_fg, dm_gt_fg),
        (fg_bg, dm_pred_fg, dm_gt_bg),
        (bg_fg, dm_pred_bg, dm_gt_fg),
        (bg_bg, dm_pred_bg, dm_gt_bg),
    )
    total: np.ndarray | float = 0.0
    for count, dp, dg in parts:
        align = (2.0 * dp * dg) / (dp * dp + dg * dg + _EPS)
        enhanced = ((align + 1.0) ** 2) * 0.25
        total = total + enhanced * count
    return total


def e_measure(
    pred: ArrayLike,
    gt: ArrayLike,
    *,
    normalize_pred: bool = False,
) -> EMeasureResult:
    """Enhanced-Alignment measure (``E_phi``) across 256 thresholds and adaptive threshold.

    Follows Fan et al. (IJCAI 2018) as implemented in BiRefNet's evaluation suite, clipped to
    ``[0, 1]`` for finite-resolution stability.

    Args:
        pred: Predicted mask of shape ``(H, W)`` or ``(H, W, 1)``.
        gt: Ground-truth mask of matching shape.
        normalize_pred: Whether to min-max normalize ``pred`` before scoring.

    Returns:
        :class:`EMeasureResult` containing ``max_e``, ``mean_e``, and ``adaptive_e``.
    """
    pred_f64, _, gt_bin = _prepare_mask_pair(pred, gt, normalize_pred=normalize_pred)
    gt_fg_numel = int(np.count_nonzero(gt_bin))
    gt_size = gt_bin.size
    denom = float(gt_size - 1) + _EPS if gt_size > 1 else 1.0

    # Adaptive threshold E-measure
    adaptive_thr = min(2.0 * float(np.mean(pred_f64)), 1.0)
    bin_pred = pred_f64 >= adaptive_thr
    adp_fg_fg = float(np.count_nonzero(bin_pred & gt_bin))
    adp_fg_bg = float(np.count_nonzero(bin_pred & ~gt_bin))
    adp_pred_fg = adp_fg_fg + adp_fg_bg
    adp_pred_bg = float(gt_size) - adp_pred_fg
    adp_sum = _enhanced_alignment_sum(
        adp_fg_fg,
        adp_fg_bg,
        adp_pred_fg,
        adp_pred_bg,
        gt_fg_numel,
        gt_size,
    )
    adaptive_e = float(np.clip(float(adp_sum) / denom, 0.0, 1.0))

    # 256-threshold E-measure curve
    pred_u8 = np.rint(pred_f64 * 255.0).astype(np.uint8)
    bins = np.arange(257, dtype=np.int64)
    fg_fg_hist, _ = np.histogram(pred_u8[gt_bin], bins=bins)
    fg_bg_hist, _ = np.histogram(pred_u8[~gt_bin], bins=bins)
    fg_fg_cum = np.cumsum(np.flip(fg_fg_hist), axis=0).astype(np.float64)
    fg_bg_cum = np.cumsum(np.flip(fg_bg_hist), axis=0).astype(np.float64)
    pred_fg_cum = fg_fg_cum + fg_bg_cum
    pred_bg_cum = float(gt_size) - pred_fg_cum
    curve_sum = _enhanced_alignment_sum(
        fg_fg_cum,
        fg_bg_cum,
        pred_fg_cum,
        pred_bg_cum,
        gt_fg_numel,
        gt_size,
    )
    curve = np.clip(np.asarray(curve_sum, dtype=np.float64) / denom, 0.0, 1.0)
    return EMeasureResult(
        max_e=float(np.max(curve)),
        mean_e=float(np.mean(curve)),
        adaptive_e=adaptive_e,
    )


def evaluate_mask_pair(
    pred: ArrayLike,
    gt: ArrayLike,
    *,
    iou_threshold: float = 0.5,
    s_alpha: float = 0.5,
    f_beta_sq: float = 0.3,
    weighted_f_beta_sq: float = 1.0,
    normalize_pred: bool = False,
) -> SegmentationMetrics:
    """Evaluate all standard DIS/SOD/Matting metrics for a single prediction/ground-truth pair.

    Args:
        pred: Predicted mask of shape ``(H, W)`` or ``(H, W, 1)``.
        gt: Ground-truth mask of matching shape.
        iou_threshold: Binarization threshold for :func:`iou_metric`.
        s_alpha: Object-vs-region weight for :func:`s_measure`.
        f_beta_sq: Squared beta weight for :func:`f_measure` curve and adaptive scores.
        weighted_f_beta_sq: Squared beta weight for spatially weighted F-measure.
        normalize_pred: Whether to min-max normalize ``pred`` for S/F/E measures.

    Returns:
        Frozen :class:`SegmentationMetrics` summary dataclass.
    """
    mae = mae_metric(pred, gt)
    sm = s_measure(pred, gt, alpha=s_alpha, normalize_pred=normalize_pred)
    fm = f_measure(
        pred,
        gt,
        beta_sq=f_beta_sq,
        weighted_beta_sq=weighted_f_beta_sq,
        normalize_pred=normalize_pred,
    )
    em = e_measure(pred, gt, normalize_pred=normalize_pred)
    iou = iou_metric(pred, gt, threshold=iou_threshold)
    return SegmentationMetrics(
        mae=mae,
        s_measure=sm,
        max_f=fm.max_f,
        mean_f=fm.mean_f,
        adaptive_f=fm.adaptive_f,
        weighted_f=fm.weighted_f,
        max_e=em.max_e,
        mean_e=em.mean_e,
        adaptive_e=em.adaptive_e,
        iou=iou,
    )
