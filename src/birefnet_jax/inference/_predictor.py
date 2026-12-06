"""JIT-compiled BiRefNet inference predictor for masks, RGBA cutouts, and image batches."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np
from flax import nnx

from birefnet_jax.inference._foreground import apply_alpha_cutout
from birefnet_jax.inference._preprocess import (
    load_image_rgb,
    postprocess_mask,
    preprocess_batch,
    preprocess_image,
)
from birefnet_jax.models import BiRefNet
from birefnet_jax.quantize._profile import enable_compilation_cache
from birefnet_jax.types import Precision
from birefnet_jax.weights import PRETRAINED_MODELS, load_pretrained


@dataclass(frozen=True, slots=True)
class PredictorConfig:
    """Configuration for :class:`BiRefNetPredictor`.

    Attributes:
        input_size: Model input resolution ``(height, width)``.
        precision: Floating-point compute precision.
        refine_foreground: Whether :meth:`BiRefNetPredictor.predict_rgba` applies blur-fusion
            foreground color estimation.
        foreground_radius: Coarse blur radius in pixels for foreground refinement.
        enable_cache: Whether to activate JAX's persistent XLA compilation cache on construction.
    """

    input_size: tuple[int, int] = (1024, 1024)
    precision: Precision = Precision.FLOAT32
    refine_foreground: bool = True
    foreground_radius: int = 90
    enable_cache: bool = True

    def __post_init__(self) -> None:
        h, w = self.input_size
        if h <= 0 or w <= 0:
            msg = f"input_size must have positive (height, width), got {self.input_size}."
            raise ValueError(msg)
        if self.foreground_radius < 1:
            msg = f"foreground_radius must be >= 1, got {self.foreground_radius}."
            raise ValueError(msg)


@nnx.jit
def _forward_logits(model: BiRefNet, x: jax.Array) -> jax.Array:
    """Run jitted eval-mode BiRefNet forward pass and return the finest segmentation logits."""
    return model(x, train=False).preds[-1]


def _resolve_rgb(image: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image, (str, Path)):
        return load_image_rgb(image)
    return image


class BiRefNetPredictor:
    """High-level JIT-compiled BiRefNet inference wrapper for masks and RGBA cutouts.

    Args:
        model: Initialized :class:`BiRefNet` model.
        config: Immutable :class:`PredictorConfig`.
    """

    def __init__(
        self,
        model: BiRefNet,
        config: PredictorConfig = PredictorConfig(),
    ) -> None:
        self._model = model
        self._config = config
        if config.enable_cache:
            enable_compilation_cache()

    @property
    def model(self) -> BiRefNet:
        """Underlying :class:`BiRefNet` module."""
        return self._model

    @property
    def config(self) -> PredictorConfig:
        """Frozen :class:`PredictorConfig`."""
        return self._config

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "BiRefNet_lite",
        *,
        config: PredictorConfig | None = None,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
    ) -> "BiRefNetPredictor":
        """Download and construct a :class:`BiRefNetPredictor` from the pretrained registry.

        Args:
            model_name: Registered model name in :data:`birefnet_jax.weights.PRETRAINED_MODELS`.
            config: Optional :class:`PredictorConfig`; defaults to the model's recommended
                resolution in float32.
            cache_dir: Optional local weight cache directory.
            force_download: Whether to bypass cached weight files.

        Returns:
            Ready-to-run :class:`BiRefNetPredictor`.
        """
        if model_name not in PRETRAINED_MODELS:
            known = ", ".join(sorted(PRETRAINED_MODELS))
            msg = f"Unknown pretrained model {model_name!r}. Available: [{known}]."
            raise ValueError(msg)

        spec = PRETRAINED_MODELS[model_name]
        resolved_cfg = (
            config if config is not None else PredictorConfig(input_size=spec.default_resolution)
        )
        model = load_pretrained(
            model_name,
            precision=resolved_cfg.precision,
            cache_dir=cache_dir,
            force_download=force_download,
        )
        return cls(model, config=resolved_cfg)

    def predict_mask(
        self,
        image: np.ndarray | str | Path,
        *,
        as_uint8: bool = False,
    ) -> np.ndarray:
        """Predict an alpha segmentation mask restored to the input image's original resolution.

        Args:
            image: RGB array ``(H, W, 3)`` or path to an image file.
            as_uint8: Return ``uint8 [0, 255]`` when ``True`` or ``float32 [0, 1]`` when ``False``.

        Returns:
            2D mask array of shape ``(H, W)``.
        """
        rgb = _resolve_rgb(image)
        orig_hw = (rgb.shape[0], rgb.shape[1])
        x = preprocess_image(
            rgb,
            target_size=self._config.input_size,
            dtype=self._config.precision.to_dtype(),
        )
        logits = _forward_logits(self._model, x)
        return postprocess_mask(logits, orig_hw=orig_hw, as_uint8=as_uint8)

    def predict_rgba(
        self,
        image: np.ndarray | str | Path,
        *,
        refine_foreground: bool | None = None,
    ) -> np.ndarray:
        """Predict a foreground cutout as an ``RGBA uint8`` array at the input's resolution.

        Args:
            image: RGB array ``(H, W, 3)`` or path to an image file.
            refine_foreground: Optional override for :attr:`PredictorConfig.refine_foreground`.

        Returns:
            ``uint8`` RGBA cutout array of shape ``(H, W, 4)``.
        """
        rgb = _resolve_rgb(image)
        alpha = self.predict_mask(rgb, as_uint8=False)
        use_refine = (
            self._config.refine_foreground if refine_foreground is None else refine_foreground
        )
        return apply_alpha_cutout(
            rgb,
            alpha,
            refine_foreground=use_refine,
            radius=self._config.foreground_radius,
        )

    def predict_batch(
        self,
        images: Sequence[np.ndarray | str | Path],
        *,
        as_uint8: bool = False,
    ) -> list[np.ndarray]:
        """Predict masks for a batch of images in a single jitted forward pass.

        Args:
            images: Non-empty sequence of RGB arrays or image file paths (may have varying sizes).
            as_uint8: Return ``uint8 [0, 255]`` masks when ``True`` or ``float32 [0, 1]`` masks.

        Returns:
            List of 2D mask arrays, each restored to its corresponding input image's ``(H, W)``.
        """
        if not images:
            msg = "images must contain at least one image."
            raise ValueError(msg)
        rgbs = [_resolve_rgb(im) for im in images]
        batch_x = preprocess_batch(
            rgbs,
            target_size=self._config.input_size,
            dtype=self._config.precision.to_dtype(),
        )
        batch_logits = _forward_logits(self._model, batch_x)
        return [
            postprocess_mask(
                batch_logits[idx : idx + 1],
                orig_hw=(rgb.shape[0], rgb.shape[1]),
                as_uint8=as_uint8,
            )
            for idx, rgb in enumerate(rgbs)
        ]
