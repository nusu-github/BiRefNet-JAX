"""Image loading, ImageNet NHWC preprocessing, and BiRefNet mask postprocessing."""

from collections.abc import Sequence
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from birefnet_jax.models import bilinear_resize
from birefnet_jax.types import ImageNHWC, MaskNHWC

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
_MEAN_F32: np.ndarray = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
_INV_STD_F32: np.ndarray = (1.0 / np.asarray(IMAGENET_STD, dtype=np.float32)).reshape(1, 1, 3)
_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load an image from disk as a contiguous ``uint8`` RGB array of shape ``(H, W, 3)``.

    Args:
        path: Path to an image file readable by Pillow.

    Returns:
        ``uint8`` array of shape ``(H, W, 3)`` in RGB channel order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    resolved = Path(path)
    if not resolved.is_file():
        msg = f"Image file not found: {resolved}"
        raise FileNotFoundError(msg)
    with Image.open(resolved) as img_file:
        return np.ascontiguousarray(img_file.convert("RGB"), dtype=np.uint8)


def _normalize_single_rgb(
    img_rgb: np.ndarray,
    target_size: tuple[int, int],
) -> np.ndarray:
    if img_rgb.ndim != 3 or img_rgb.shape[-1] != 3:
        msg = f"Expected RGB image of shape (H, W, 3), got {img_rgb.shape}."
        raise ValueError(msg)
    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        msg = f"target_size must have positive (height, width), got {target_size}."
        raise ValueError(msg)

    if img_rgb.dtype == np.uint8:
        img_f32 = img_rgb.astype(np.float32)
        img_f32 *= 1.0 / 255.0
    else:
        img_f32 = np.array(img_rgb, dtype=np.float32, copy=True)
        if img_f32.size > 0 and float(np.max(img_f32)) > 1.0:
            img_f32 *= 1.0 / 255.0

    if img_f32.shape[0] != target_h or img_f32.shape[1] != target_w:
        img_f32 = cv2.resize(img_f32, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    img_f32 -= _MEAN_F32
    img_f32 *= _INV_STD_F32
    return img_f32


def preprocess_image(
    img_rgb: np.ndarray,
    target_size: tuple[int, int] = (1024, 1024),
    *,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> ImageNHWC:
    """Resize and ImageNet-normalize an RGB image into a batched NHWC JAX array.

    Args:
        img_rgb: RGB array of shape ``(H, W, 3)`` in ``uint8 [0, 255]`` or float ``[0, 1]``.
        target_size: Target model resolution ``(height, width)``.
        dtype: Output JAX floating-point dtype (default ``float32``).

    Returns:
        JAX array of shape ``(1, H_target, W_target, 3)`` with dtype ``dtype``.
    """
    norm = _normalize_single_rgb(img_rgb, target_size)
    return jnp.asarray(norm[None, ...], dtype=dtype)


def preprocess_batch(
    images_rgb: Sequence[np.ndarray],
    target_size: tuple[int, int] = (1024, 1024),
    *,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> ImageNHWC:
    """Resize and ImageNet-normalize a sequence of RGB images into a ``(B, H, W, 3)`` JAX array.

    Args:
        images_rgb: Non-empty sequence of RGB arrays of shape ``(H_i, W_i, 3)``.
        target_size: Shared model resolution ``(height, width)``.
        dtype: Output JAX floating-point dtype.

    Returns:
        Batched NHWC JAX array of shape ``(B, H_target, W_target, 3)``.
    """
    if not images_rgb:
        msg = "images_rgb must contain at least one image."
        raise ValueError(msg)
    stacked = np.stack([_normalize_single_rgb(im, target_size) for im in images_rgb], axis=0)
    return jnp.asarray(stacked, dtype=dtype)


def postprocess_mask(
    logits_nhwc: MaskNHWC,
    orig_hw: tuple[int, int],
    *,
    as_uint8: bool = False,
) -> np.ndarray:
    """Convert raw BiRefNet logit masks into probability or ``uint8`` masks at ``orig_hw``.

    Applies ``jax.nn.sigmoid`` in float32 followed by ``align_corners=True`` bilinear resize back
    to ``orig_hw = (H_orig, W_orig)``.

    Args:
        logits_nhwc: Logit tensor of shape ``(B, H, W, 1)``.
        orig_hw: Target spatial size ``(height, width)`` to restore.
        as_uint8: If ``True``, quantize probabilities into ``uint8 [0, 255]``; otherwise return
            ``float32`` probabilities in ``[0.0, 1.0]``.

    Returns:
        NumPy array of shape ``(H_orig, W_orig)`` when ``B == 1``, or ``(B, H_orig, W_orig)``
        when ``B > 1``.
    """
    if logits_nhwc.ndim != 4 or logits_nhwc.shape[-1] != 1:
        msg = f"Expected logits of shape (B, H, W, 1), got {logits_nhwc.shape}."
        raise ValueError(msg)
    orig_h, orig_w = orig_hw
    if orig_h <= 0 or orig_w <= 0:
        msg = f"orig_hw must have positive (height, width), got {orig_hw}."
        raise ValueError(msg)

    probs = jax.nn.sigmoid(logits_nhwc.astype(jnp.float32))
    resized = bilinear_resize(probs, (orig_h, orig_w), align_corners=True)
    arr = np.clip(np.asarray(resized[..., 0], dtype=np.float32), 0.0, 1.0)
    if arr.shape[0] == 1:
        arr = arr[0]
    if as_uint8:
        return np.rint(arr * 255.0).astype(np.uint8)
    return arr
