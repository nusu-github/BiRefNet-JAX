"""Fast multi-pass blur-fusion foreground color estimation and RGBA cutout composition."""

import cv2
import numpy as np

_EPS: float = 1e-5


def _blur_fusion_step(
    image: np.ndarray,
    fg: np.ndarray,
    bg: np.ndarray,
    alpha: np.ndarray,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Single blur-fusion foreground/background estimation pass."""
    ksize = (radius, radius)
    blurred_alpha = cv2.blur(alpha, ksize)
    if blurred_alpha.ndim == 2:
        blurred_alpha = blurred_alpha[:, :, None]

    blurred_fg = cv2.blur(fg * alpha, ksize) / (blurred_alpha + _EPS)
    blurred_bg = cv2.blur(bg * (1.0 - alpha), ksize) / ((1.0 - blurred_alpha) + _EPS)
    refined_fg = blurred_fg + alpha * (image - alpha * blurred_fg - (1.0 - alpha) * blurred_bg)
    return np.clip(refined_fg, 0.0, 1.0), blurred_bg


def estimate_foreground_blur_fusion(
    image_rgb: np.ndarray,
    alpha: np.ndarray,
    *,
    radius: int = 90,
    fine_radius: int = 6,
) -> np.ndarray:
    """Estimate clean uncontaminated foreground RGB colors using two-pass blur fusion.

    Removes background color spill along semi-transparent boundaries via a coarse pass of box
    radius ``radius`` followed by a detail-preserving pass of radius ``fine_radius``.

    Args:
        image_rgb: Input RGB image of shape ``(H, W, 3)`` in ``uint8 [0, 255]`` or float ``[0, 1]``.
        alpha: Soft alpha matte of shape ``(H, W)`` or ``(H, W, 1)`` in ``uint8 [0, 255]`` or
            float ``[0, 1]``. Resized linearly to match ``image_rgb`` if spatial shapes differ.
        radius: Coarse blur kernel size in pixels (must be ``>= 1``, default ``90``).
        fine_radius: Fine blur kernel size in pixels (must be ``>= 1``, default ``6``).

    Returns:
        Estimated foreground RGB array of shape ``(H, W, 3)``. Matches ``uint8`` when
        ``image_rgb.dtype == np.uint8``, otherwise returns ``float32`` in ``[0.0, 1.0]``.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        msg = f"Expected RGB image of shape (H, W, 3), got {image_rgb.shape}."
        raise ValueError(msg)
    if radius < 1 or fine_radius < 1:
        msg = (
            f"radius and fine_radius must be >= 1, got radius={radius}, fine_radius={fine_radius}."
        )
        raise ValueError(msg)

    alpha_2d = alpha[..., 0] if alpha.ndim == 3 and alpha.shape[-1] == 1 else alpha
    if alpha_2d.ndim != 2:
        msg = f"Expected 2D alpha matte (or HxWx1), got shape {alpha.shape}."
        raise ValueError(msg)

    return_uint8 = image_rgb.dtype == np.uint8
    img_f32 = (
        image_rgb.astype(np.float32) / 255.0
        if return_uint8
        else np.clip(image_rgb.astype(np.float32), 0.0, 1.0)
    )

    if alpha_2d.dtype == np.uint8 or (alpha_2d.size > 0 and float(np.max(alpha_2d)) > 1.0):
        alpha_f32 = np.clip(alpha_2d.astype(np.float32) / 255.0, 0.0, 1.0)
    else:
        alpha_f32 = np.clip(alpha_2d.astype(np.float32), 0.0, 1.0)

    height, width = img_f32.shape[:2]
    if alpha_f32.shape != (height, width):
        alpha_f32 = cv2.resize(alpha_f32, (width, height), interpolation=cv2.INTER_LINEAR)

    alpha_3d = alpha_f32[:, :, None]
    fg_coarse, bg_coarse = _blur_fusion_step(img_f32, img_f32, img_f32, alpha_3d, radius)
    fg_fine, _ = _blur_fusion_step(img_f32, fg_coarse, bg_coarse, alpha_3d, fine_radius)

    if return_uint8:
        return np.rint(fg_fine * 255.0).astype(np.uint8)
    return fg_fine.astype(np.float32)


def apply_alpha_cutout(
    image_rgb: np.ndarray,
    alpha: np.ndarray,
    *,
    refine_foreground: bool = True,
    radius: int = 90,
) -> np.ndarray:
    """Compose an ``RGBA uint8`` foreground cutout from an RGB image and predicted alpha matte.

    Args:
        image_rgb: Input RGB image of shape ``(H, W, 3)`` in ``uint8 [0, 255]`` or float ``[0, 1]``.
        alpha: Predicted alpha matte of shape ``(H, W)`` or ``(H, W, 1)`` in float ``[0, 1]`` or
            ``uint8 [0, 255]``.
        refine_foreground: When ``True``, applies :func:`estimate_foreground_blur_fusion` to remove
            background color bleed along foreground edges before combining with alpha.
        radius: Coarse blur radius passed to :func:`estimate_foreground_blur_fusion`.

    Returns:
        Contiguous ``uint8`` RGBA array of shape ``(H, W, 4)``.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        msg = f"Expected RGB image of shape (H, W, 3), got {image_rgb.shape}."
        raise ValueError(msg)

    rgb_u8 = (
        image_rgb
        if image_rgb.dtype == np.uint8
        else np.rint(np.clip(image_rgb.astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    )

    alpha_2d = alpha[..., 0] if alpha.ndim == 3 and alpha.shape[-1] == 1 else alpha
    if alpha_2d.ndim != 2:
        msg = f"Expected 2D alpha matte (or HxWx1), got shape {alpha.shape}."
        raise ValueError(msg)

    if alpha_2d.dtype == np.uint8 or (alpha_2d.size > 0 and float(np.max(alpha_2d)) > 1.0):
        alpha_f32 = np.clip(alpha_2d.astype(np.float32) / 255.0, 0.0, 1.0)
    else:
        alpha_f32 = np.clip(alpha_2d.astype(np.float32), 0.0, 1.0)

    height, width = rgb_u8.shape[:2]
    if alpha_f32.shape != (height, width):
        alpha_f32 = cv2.resize(alpha_f32, (width, height), interpolation=cv2.INTER_LINEAR)

    fg_u8 = (
        estimate_foreground_blur_fusion(rgb_u8, alpha_f32, radius=radius)
        if refine_foreground
        else rgb_u8
    )
    alpha_u8 = np.rint(alpha_f32 * 255.0).astype(np.uint8)
    return np.ascontiguousarray(np.concatenate([fg_u8, alpha_u8[:, :, None]], axis=-1))
