"""Pure-JAX Structural Similarity Index (SSIM) loss in NHWC layout."""

import jax
import jax.numpy as jnp

from birefnet_jax.types import ImageNHWC

_C1: float = 0.01**2
_C2: float = 0.03**2


def _gaussian_1d(window_size: int, sigma: float) -> jax.Array:
    """Create a normalized 1D Gaussian kernel of length ``window_size``."""
    coords = jnp.arange(window_size, dtype=jnp.float32) - float(window_size // 2)
    gauss = jnp.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return gauss / jnp.sum(gauss)


def _depthwise_gaussian_filter_nhwc(
    x: jax.Array,
    kernel_1d: jax.Array,
    pad: int,
) -> jax.Array:
    """Apply zero-padded separable 2D depthwise Gaussian convolution to an NHWC tensor."""
    channels = x.shape[-1]
    k_h = jnp.broadcast_to(kernel_1d[:, None, None, None], (kernel_1d.shape[0], 1, 1, channels))
    k_w = jnp.broadcast_to(kernel_1d[None, :, None, None], (1, kernel_1d.shape[0], 1, channels))
    h_filtered = jax.lax.conv_general_dilated(
        x,
        k_h,
        window_strides=(1, 1),
        padding=((pad, pad), (0, 0)),
        feature_group_count=channels,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return jax.lax.conv_general_dilated(
        h_filtered,
        k_w,
        window_strides=(1, 1),
        padding=((0, 0), (pad, pad)),
        feature_group_count=channels,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )


def ssim_loss(
    preds: ImageNHWC,
    targets: ImageNHWC,
    *,
    window_size: int = 11,
    sigma: float = 1.5,
) -> jax.Array:
    """Structural Similarity Index (SSIM) loss on NHWC probability maps.

    Uses a zero-padded ``window_size x window_size`` Gaussian window with standard deviation
    ``sigma`` and stability constants ``C1 = 0.01**2``, ``C2 = 0.03**2``. Returns
    ``(1 - mean(SSIM(preds, targets))) / 2`` in ``[0, 1]``, where ``0`` indicates identical maps.

    Args:
        preds: Predicted probabilities in ``[0, 1]`` of shape ``(B, H, W, C)``.
        targets: Target masks in ``[0, 1]`` of shape ``(B, H, W, C)``.
        window_size: Positive odd integer Gaussian window size (default ``11``).
        sigma: Positive standard deviation of the Gaussian kernel (default ``1.5``).

    Returns:
        Scalar float32 SSIM loss.
    """
    if window_size <= 0 or window_size % 2 == 0:
        msg = f"window_size must be a positive odd integer, got {window_size}."
        raise ValueError(msg)
    if sigma <= 0.0:
        msg = f"sigma must be positive, got {sigma}."
        raise ValueError(msg)
    if preds.ndim != 4 or targets.ndim != 4:
        msg = f"Expected 4D NHWC tensors, got preds={preds.shape}, targets={targets.shape}."
        raise ValueError(msg)

    x = preds.astype(jnp.float32)
    y = targets.astype(jnp.float32)
    pad = window_size // 2
    kernel_1d = _gaussian_1d(window_size, sigma)

    mu1 = _depthwise_gaussian_filter_nhwc(x, kernel_1d, pad)
    mu2 = _depthwise_gaussian_filter_nhwc(y, kernel_1d, pad)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _depthwise_gaussian_filter_nhwc(x * x, kernel_1d, pad) - mu1_sq
    sigma2_sq = _depthwise_gaussian_filter_nhwc(y * y, kernel_1d, pad) - mu2_sq
    sigma12 = _depthwise_gaussian_filter_nhwc(x * y, kernel_1d, pad) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + _C1) * (2.0 * sigma12 + _C2)
    denominator = (mu1_sq + mu2_sq + _C1) * (sigma1_sq + sigma2_sq + _C2)
    ssim_map = numerator / denominator
    return 1.0 - (1.0 + jnp.mean(ssim_map)) * 0.5
