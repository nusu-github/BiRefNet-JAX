"""Deterministic joint image/mask augmentations for BiRefNet segmentation training."""

from dataclasses import dataclass

import cv2
import grain
import numpy as np
from PIL import Image, ImageEnhance

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True, slots=True)
class AugmentConfig:
    """Configuration for deterministic joint image/mask preprocessing and augmentation.

    All stochastic operations consume a per-record ``np.random.Generator`` supplied by Grain.
    Set ``enable_augment=False`` for deterministic validation or inference preprocessing (resize
    and ImageNet normalization only).
    """

    image_size: tuple[int, int] = (1024, 1024)
    enable_augment: bool = True
    enable_background_synthesis: bool = False
    enable_flip: bool = True
    flip_prob: float = 0.5
    enable_crop: bool = False
    crop_border_ratio: float = 0.1
    enable_rotate: bool = True
    rotate_prob: float = 0.2
    rotate_max_angle: float = 15.0
    enable_color_jitter: bool = True
    enable_pepper_noise: bool = True
    pepper_noise_ratio: float = 0.0015
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD

    def __post_init__(self) -> None:
        height, width = self.image_size
        if height <= 0 or width <= 0:
            msg = f"image_size must have positive (height, width), got {self.image_size}."
            raise ValueError(msg)
        if not 0.0 <= self.flip_prob <= 1.0:
            msg = f"flip_prob must be in [0, 1], got {self.flip_prob}."
            raise ValueError(msg)
        if not 0.0 <= self.crop_border_ratio < 0.5:
            msg = f"crop_border_ratio must be in [0, 0.5), got {self.crop_border_ratio}."
            raise ValueError(msg)
        if not 0.0 <= self.rotate_prob <= 1.0:
            msg = f"rotate_prob must be in [0, 1], got {self.rotate_prob}."
            raise ValueError(msg)
        if self.rotate_max_angle < 0.0:
            msg = f"rotate_max_angle must be non-negative, got {self.rotate_max_angle}."
            raise ValueError(msg)
        if not 0.0 <= self.pepper_noise_ratio <= 1.0:
            msg = f"pepper_noise_ratio must be in [0, 1], got {self.pepper_noise_ratio}."
            raise ValueError(msg)
        if any(s <= 0.0 for s in self.std):
            msg = f"std entries must all be positive, got {self.std}."
            raise ValueError(msg)


def _synthesize_background(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Composite foreground over a synthetic solid background (grayscale, hard-negative, or RGB)."""
    fg = image.astype(np.float32)
    alpha = mask.astype(np.float32)[..., None] / 255.0
    bg = np.zeros_like(fg)

    choice = float(rng.random())
    if choice < 0.4:
        bg[:, :, :] = float(rng.integers(0, 256))
    elif choice < 0.8:
        fg_pixels = int(np.count_nonzero(alpha > 0.0))
        if fg_pixels > 0:
            fg_mean = np.sum(fg * alpha, axis=(0, 1)) / float(fg_pixels)
        else:
            fg_mean = np.mean(fg, axis=(0, 1))
        direction = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
        delta = (255.0 - fg_mean if direction > 0.0 else fg_mean) * (float(rng.random()) * 0.2)
        bg[:, :, :] = fg_mean + delta * direction
    else:
        bg[:, :, :] = rng.integers(0, 256, size=(1, 1, 3)).astype(np.float32)

    composited = fg * alpha + bg * (1.0 - alpha)
    return np.clip(composited, 0.0, 255.0).astype(np.uint8)


def _random_horizontal_flip(
    image: np.ndarray,
    mask: np.ndarray,
    flip_prob: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if float(rng.random()) < flip_prob:
        return np.ascontiguousarray(image[:, ::-1, :]), np.ascontiguousarray(mask[:, ::-1])
    return image, mask


def _random_central_crop(
    image: np.ndarray,
    mask: np.ndarray,
    border_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    border = int(min(width, height) * border_ratio)
    if border <= 0:
        return image, mask
    crop_w = int(rng.integers(width - border, width))
    crop_h = int(rng.integers(height - border, height))
    x0 = (width - crop_w) >> 1
    y0 = (height - crop_h) >> 1
    return (
        np.ascontiguousarray(image[y0 : y0 + crop_h, x0 : x0 + crop_w]),
        np.ascontiguousarray(mask[y0 : y0 + crop_h, x0 : x0 + crop_w]),
    )


def _random_rotate(
    image: np.ndarray,
    mask: np.ndarray,
    rotate_prob: float,
    max_angle: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if max_angle <= 0.0 or float(rng.random()) >= rotate_prob:
        return image, mask
    angle = float(rng.uniform(-max_angle, max_angle))
    pil_img = Image.fromarray(image, mode="RGB").rotate(angle, resample=Image.Resampling.BICUBIC)
    pil_msk = Image.fromarray(mask, mode="L").rotate(angle, resample=Image.Resampling.BICUBIC)
    return np.asarray(pil_img, dtype=np.uint8), np.asarray(pil_msk, dtype=np.uint8)


def _color_jitter(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pil_img = Image.fromarray(image, mode="RGB")
    bright_factor = float(rng.integers(5, 16)) / 10.0
    pil_img = ImageEnhance.Brightness(pil_img).enhance(bright_factor)
    contrast_factor = float(rng.integers(5, 16)) / 10.0
    pil_img = ImageEnhance.Contrast(pil_img).enhance(contrast_factor)
    color_factor = float(rng.integers(0, 21)) / 10.0
    pil_img = ImageEnhance.Color(pil_img).enhance(color_factor)
    sharp_factor = float(rng.integers(0, 31)) / 10.0
    pil_img = ImageEnhance.Sharpness(pil_img).enhance(sharp_factor)
    return np.asarray(pil_img, dtype=np.uint8)


def _random_pepper_noise(
    image: np.ndarray,
    noise_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    height, width = image.shape[:2]
    num_noise = int(noise_ratio * height * width)
    if num_noise <= 0:
        return image
    out = image.copy()
    ys = rng.integers(0, height, size=num_noise)
    xs = rng.integers(0, width, size=num_noise)
    vals = (rng.integers(0, 2, size=num_noise) * 255).astype(np.uint8)
    out[ys, xs] = vals[:, None]
    return out


def apply_segmentation_transforms(
    image: np.ndarray,
    mask: np.ndarray,
    config: AugmentConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Apply deterministic joint segmentation augmentations, resize, and ImageNet normalization.

    Args:
        image: Input ``uint8`` RGB image of shape ``(H_in, W_in, 3)``.
        mask: Input ``uint8`` grayscale mask of shape ``(H_in, W_in)`` or ``(H_in, W_in, 1)``.
        config: Frozen :class:`AugmentConfig` controlling active transforms and output resolution.
        rng: Per-record ``np.random.Generator`` driving all stochastic operations.

    Returns:
        Dictionary with float32 arrays:
        - ``"image"``: shape ``(H, W, 3)`` normalized as ``(x / 255.0 - mean) / std``
        - ``"mask"``: shape ``(H, W, 1)`` scaled to ``[0.0, 1.0]``
    """
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if image.ndim != 3 or image.shape[-1] != 3:
        msg = f"Expected RGB image of shape (H, W, 3), got {image.shape}."
        raise ValueError(msg)
    if mask.ndim != 2 or mask.shape != image.shape[:2]:
        msg = f"Expected 2D mask matching image spatial shape {image.shape[:2]}, got {mask.shape}."
        raise ValueError(msg)

    img = np.ascontiguousarray(image, dtype=np.uint8)
    msk = np.ascontiguousarray(mask, dtype=np.uint8)

    if config.enable_augment:
        if config.enable_background_synthesis:
            img = _synthesize_background(img, msk, rng)
        if config.enable_flip:
            img, msk = _random_horizontal_flip(img, msk, config.flip_prob, rng)
        if config.enable_crop:
            img, msk = _random_central_crop(img, msk, config.crop_border_ratio, rng)
        if config.enable_rotate:
            img, msk = _random_rotate(
                img,
                msk,
                config.rotate_prob,
                config.rotate_max_angle,
                rng,
            )
        if config.enable_color_jitter:
            img = _color_jitter(img, rng)
        if config.enable_pepper_noise:
            img = _random_pepper_noise(img, config.pepper_noise_ratio, rng)

    target_h, target_w = config.image_size
    if img.shape[0] != target_h or img.shape[1] != target_w:
        img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    mean = np.asarray(config.mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(config.std, dtype=np.float32).reshape(1, 1, 3)

    img_f32 = (img.astype(np.float32) / 255.0 - mean) / std
    msk_f32 = (msk.astype(np.float32) / 255.0)[..., None]
    return {"image": img_f32, "mask": msk_f32}


class JointSegmentationTransform(grain.transforms.RandomMap):
    """Grain ``RandomMap`` applying deterministic joint image/mask transforms per record."""

    def __init__(self, config: AugmentConfig) -> None:
        self._config = config

    @property
    def config(self) -> AugmentConfig:
        """Frozen augmentation configuration used by this transform."""
        return self._config

    def random_map(  # type: ignore[override,bad-override]
        self,
        element: dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        return apply_segmentation_transforms(
            element["image"],
            element["mask"],
            self._config,
            rng,
        )

    def __repr__(self) -> str:
        return f"JointSegmentationTransform(config={self._config!r})"
