"""JIT-compiled BiRefNet inference predictor for masks, RGBA cutouts, and image batches."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from birefnet_jax.inference._foreground import apply_alpha_cutout
from birefnet_jax.inference._preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_image_rgb,
    preprocess_batch,
    preprocess_image,
)
from birefnet_jax.models import BiRefNet, bilinear_resize
from birefnet_jax.models._birefnet import prepare_eval_state
from birefnet_jax.quantize._profile import enable_compilation_cache
from birefnet_jax.quantize._recipes import QuantRecipe, QuantScheme, quantize_model
from birefnet_jax.types import Precision
from birefnet_jax.weights import PRETRAINED_MODELS, load_pretrained


def _resolve_quant_recipe(
    quantize: QuantRecipe | QuantScheme | str | None,
) -> QuantRecipe | None:
    if quantize is None:
        return None
    if isinstance(quantize, QuantRecipe):
        return quantize
    return QuantRecipe.birefnet_safe(scheme=QuantScheme(quantize))


@dataclass(frozen=True, slots=True)
class PredictorConfig:
    """Configuration for :class:`BiRefNetPredictor`.

    Attributes:
        input_size: Model input resolution ``(height, width)``.
        precision: Floating-point compute precision.
        quantize: Optional data-free :class:`QuantRecipe`, :class:`QuantScheme`, or scheme string
            (e.g. ``"w8_int8"``, ``"w4_nf4"``) compressing weights analytically for low-VRAM GPUs.
        refine_foreground: Whether :meth:`BiRefNetPredictor.predict_rgba` applies blur-fusion
            foreground color estimation.
        foreground_radius: Coarse blur radius in pixels for foreground refinement.
        enable_cache: Whether to activate JAX's persistent XLA compilation cache on construction.
    """

    input_size: tuple[int, int] = (1024, 1024)
    precision: Precision = Precision.FLOAT32
    quantize: QuantRecipe | QuantScheme | str | None = None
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
        _resolve_quant_recipe(self.quantize)


def _finalize_probs_mask(
    probs_nhwc: jax.Array,
    orig_hw: tuple[int, int],
    *,
    as_uint8: bool = False,
) -> np.ndarray:
    """Resize float32 sigmoid probabilities to ``orig_hw`` and convert to a 2D NumPy mask."""
    resized = (
        probs_nhwc
        if (probs_nhwc.shape[1], probs_nhwc.shape[2]) == orig_hw
        else bilinear_resize(probs_nhwc, orig_hw, align_corners=True)
    )
    arr = np.clip(np.asarray(resized[..., 0], dtype=np.float32), 0.0, 1.0)
    if arr.shape[0] == 1:
        arr = arr[0]
    if as_uint8:
        return np.rint(arr * 255.0).astype(np.uint8)
    return arr


def _resolve_rgb(image: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image, (str, Path)):
        return load_image_rgb(image)
    return image


class BiRefNetPredictor:
    """High-level JIT-compiled BiRefNet inference wrapper for masks and RGBA cutouts.

    Pre-splits the underlying Flax NNX module into a pure ``(graphdef, state)`` pair and passes
    ``state`` explicitly to ``jax.jit``-compiled forward functions so parameter buffers are never
    constant-folded or duplicated across executables. Call :meth:`sync_weights` if
    ``predictor.model`` parameters are mutated in place after construction.

    Args:
        model: Initialized :class:`BiRefNet` model.
        config: Immutable :class:`PredictorConfig`.
    """

    def __init__(
        self,
        model: BiRefNet,
        config: PredictorConfig = PredictorConfig(),
        *,
        _prepared_inplace: bool = False,
    ) -> None:
        self._model = model
        self._config = config
        if config.enable_cache:
            enable_compilation_cache()
        self._graphdef: nnx.GraphDef[BiRefNet]
        self._state: nnx.State
        self._forward_probs_fn: Callable[[nnx.State, jax.Array], jax.Array]
        self._forward_probs_u8_fn: Callable[[nnx.State, jax.Array], jax.Array]
        self.sync_weights(_inplace=_prepared_inplace)

    def sync_weights(self, *, _inplace: bool = False) -> None:
        """Refresh the cached pure-JAX inference state from :attr:`model`."""
        recipe = _resolve_quant_recipe(self._config.quantize)
        if recipe is not None and not hasattr(type(self._model), "_unquantized_type"):
            self._model = quantize_model(self._model, recipe, inplace=_inplace)

        graphdef, state = prepare_eval_state(self._model, fold_bn=True, inplace=_inplace)
        self._graphdef = graphdef
        self._state = state
        compute_dtype = self._config.precision.to_dtype()
        mean_arr = jnp.asarray(IMAGENET_MEAN, dtype=jnp.float32).reshape(1, 1, 1, 3)
        inv_std_arr = (1.0 / jnp.asarray(IMAGENET_STD, dtype=jnp.float32)).reshape(1, 1, 1, 3)
        inv_255 = jnp.asarray(1.0 / 255.0, dtype=jnp.float32)

        @jax.jit
        def _forward_probs(st: nnx.State, x: jax.Array) -> jax.Array:
            mod = nnx.merge(graphdef, st)
            logits = mod(x, train=False).preds[-1]
            return jax.nn.sigmoid(logits.astype(jnp.float32))

        @jax.jit
        def _forward_probs_u8(st: nnx.State, x_u8: jax.Array) -> jax.Array:
            x = ((x_u8.astype(jnp.float32) * inv_255 - mean_arr) * inv_std_arr).astype(
                compute_dtype
            )
            mod = nnx.merge(graphdef, st)
            logits = mod(x, train=False).preds[-1]
            return jax.nn.sigmoid(logits.astype(jnp.float32))

        self._forward_probs_fn = _forward_probs
        self._forward_probs_u8_fn = _forward_probs_u8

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
        """Download and construct a :class:`BiRefNetPredictor` with CPU-staged weight preparation.

        Loads checkpoint parameters on host CPU memory, folds eval ``BatchNorm`` layers, applies
        optional data-free analytical quantization (``config.quantize``), and transfers only the
        final compact weight state onto the target accelerator.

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
            quantize=resolved_cfg.quantize,
            eval_mode=True,
            cache_dir=cache_dir,
            force_download=force_download,
        )
        return cls(model, config=resolved_cfg, _prepared_inplace=True)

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
        if rgb.dtype == np.uint8 and orig_hw == self._config.input_size:
            # Upload compact uint8 directly (4x smaller H2D) and normalize on accelerator.
            probs = self._forward_probs_u8_fn(self._state, jnp.asarray(rgb[None, ...]))
        else:
            x = preprocess_image(
                rgb,
                target_size=self._config.input_size,
                dtype=self._config.precision.to_dtype(),
            )
            probs = self._forward_probs_fn(self._state, x)
        return _finalize_probs_mask(probs, orig_hw=orig_hw, as_uint8=as_uint8)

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
        batch_probs = self._forward_probs_fn(self._state, batch_x)
        return [
            _finalize_probs_mask(
                batch_probs[idx : idx + 1],
                orig_hw=(rgb.shape[0], rgb.shape[1]),
                as_uint8=as_uint8,
            )
            for idx, rgb in enumerate(rgbs)
        ]
