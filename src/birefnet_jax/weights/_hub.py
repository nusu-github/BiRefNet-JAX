"""Pretrained HuggingFace model registry and atomic weight downloader."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from flax import nnx

from birefnet_jax.models._birefnet import (
    BiRefNet,
    BiRefNetConfig,
    birefnet_swin_l_config,
    birefnet_swin_t_config,
    prepare_eval_state,
)
from birefnet_jax.types import Precision
from birefnet_jax.weights._converters import load_birefnet_weights
from birefnet_jax.weights._pytorch_io import load_pytorch_state_dict, load_safetensors_state_dict

if TYPE_CHECKING:
    from birefnet_jax.quantize._recipes import QuantRecipe, QuantScheme

_HF_BASE_URL = "https://huggingface.co"
_CHUNK_BYTES = 1024 * 1024  # 1 MiB


@dataclass(frozen=True, slots=True)
class PretrainedModelSpec:
    """Registry entry describing an official pretrained BiRefNet v1 checkpoint.

    Attributes:
        name: Short registry name (e.g. ``"BiRefNet"``, ``"BiRefNet_lite"``).
        repo_id: HuggingFace Hub repository ID (e.g. ``"ZhengPeng7/BiRefNet"``).
        filename: Checkpoint filename inside the repository.
        config: Matching :class:`BiRefNetConfig` for this checkpoint.
        default_resolution: Recommended inference ``(height, width)``.
        description: Short description of training data / target domain.
    """

    name: str
    repo_id: str
    filename: str
    config: BiRefNetConfig
    default_resolution: tuple[int, int]
    description: str


PRETRAINED_MODELS: dict[str, PretrainedModelSpec] = {
    "BiRefNet": PretrainedModelSpec(
        name="BiRefNet",
        repo_id="ZhengPeng7/BiRefNet",
        filename="model.safetensors",
        config=birefnet_swin_l_config(),
        default_resolution=(1024, 1024),
        description="General-purpose dichotomous image segmentation (Swin-Large, 1024x1024).",
    ),
    "BiRefNet_lite": PretrainedModelSpec(
        name="BiRefNet_lite",
        repo_id="ZhengPeng7/BiRefNet_lite",
        filename="model.safetensors",
        config=birefnet_swin_t_config(),
        default_resolution=(1024, 1024),
        description="Lightweight general-purpose segmentation (Swin-Tiny, 1024x1024).",
    ),
    "BiRefNet_lite-2K": PretrainedModelSpec(
        name="BiRefNet_lite-2K",
        repo_id="ZhengPeng7/BiRefNet_lite-2K",
        filename="model.safetensors",
        config=birefnet_swin_t_config(),
        default_resolution=(1440, 2560),
        description="Lightweight high-resolution 2K segmentation (Swin-Tiny, 1440x2560).",
    ),
    "BiRefNet-matting": PretrainedModelSpec(
        name="BiRefNet-matting",
        repo_id="ZhengPeng7/BiRefNet-matting",
        filename="model.safetensors",
        config=birefnet_swin_l_config(),
        default_resolution=(1024, 1024),
        description="Trimap-free general image matting (Swin-Large, 1024x1024).",
    ),
    "BiRefNet-portrait": PretrainedModelSpec(
        name="BiRefNet-portrait",
        repo_id="ZhengPeng7/BiRefNet-portrait",
        filename="model.safetensors",
        config=birefnet_swin_l_config(),
        default_resolution=(1024, 1024),
        description="Human portrait segmentation and matting (Swin-Large, 1024x1024).",
    ),
    "BiRefNet_HR": PretrainedModelSpec(
        name="BiRefNet_HR",
        repo_id="ZhengPeng7/BiRefNet_HR",
        filename="model.safetensors",
        config=birefnet_swin_l_config(),
        default_resolution=(2048, 2048),
        description="High-resolution general segmentation (Swin-Large, 2048x2048).",
    ),
    "BiRefNet-DIS5K": PretrainedModelSpec(
        name="BiRefNet-DIS5K",
        repo_id="ZhengPeng7/BiRefNet-DIS5K",
        filename="model.safetensors",
        config=birefnet_swin_l_config(),
        default_resolution=(1024, 1024),
        description="DIS5K benchmark dichotomous image segmentation (Swin-Large, 1024x1024).",
    ),
}


def default_cache_dir() -> Path:
    """Return the local cache directory for downloaded BiRefNet weights."""
    env_dir = os.environ.get("BIREFNET_JAX_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "birefnet_jax"


def _resolve_repo_and_file(model_name_or_repo: str, filename: str | None) -> tuple[str, str]:
    if model_name_or_repo in PRETRAINED_MODELS:
        spec = PRETRAINED_MODELS[model_name_or_repo]
        return spec.repo_id, filename if filename is not None else spec.filename
    if "/" not in model_name_or_repo or model_name_or_repo.startswith("/"):
        known = ", ".join(sorted(PRETRAINED_MODELS))
        msg = (
            f"Unknown model name '{model_name_or_repo}'. "
            f"Choose one of [{known}] or pass a HuggingFace 'org/repo' identifier."
        )
        raise ValueError(msg)
    return model_name_or_repo, filename if filename is not None else "model.safetensors"


def download_weights(
    model_name_or_repo: str,
    *,
    filename: str | None = None,
    cache_dir: str | Path | None = None,
    revision: str = "main",
    force_download: bool = False,
    timeout: float = 60.0,
    base_url: str = _HF_BASE_URL,
) -> Path:
    """Download pretrained weights atomically into the local cache directory.

    Streams the file to a temporary sibling file and commits via ``os.replace`` so
    interrupted transfers never leave partial or corrupt files in the cache.

    Args:
        model_name_or_repo: Registry key from :data:`PRETRAINED_MODELS` or a
            HuggingFace ``"org/repo"`` identifier.
        filename: Override filename inside the repo (defaults to ``"model.safetensors"``).
        cache_dir: Local cache root; defaults to ``$BIREFNET_JAX_CACHE_DIR`` or
            ``~/.cache/birefnet_jax``.
        revision: Git revision / branch on HuggingFace Hub.
        force_download: Re-download even if the cached file already exists.
        timeout: HTTP socket timeout in seconds.
        base_url: Base Hub URL (overridable in tests).

    Returns:
        Path to the cached local weight file.

    Raises:
        ValueError: If ``model_name_or_repo`` is invalid or the downloaded file is empty.
        urllib.error.URLError: On network failure.
    """
    repo_id, target_filename = _resolve_repo_and_file(model_name_or_repo, filename)
    root = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
    safe_repo_dir = repo_id.replace("/", "--")
    dest_dir = root / safe_repo_dir / revision
    dest_path = dest_dir / target_filename

    if dest_path.is_file() and not force_download:
        return dest_path

    dest_dir.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/{repo_id}/resolve/{revision}/{target_filename}"
    headers = {"User-Agent": "birefnet-jax/0.1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    request = urllib.request.Request(url, headers=headers)
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=".download_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as out_f, urllib.request.urlopen(request, timeout=timeout) as resp:
            while True:
                chunk = resp.read(_CHUNK_BYTES)
                if not chunk:
                    break
                out_f.write(chunk)
                total_bytes += len(chunk)
            out_f.flush()
            os.fsync(out_f.fileno())
        if total_bytes == 0:
            msg = f"Downloaded empty weight file from '{url}'."
            raise ValueError(msg)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return dest_path


def _active_default_device() -> Any:
    """Return the active default JAX device, respecting ``jax.default_device`` contexts."""
    probe = jnp.empty((0,), dtype=jnp.float32)
    devices = probe.devices()
    if devices:
        return next(iter(devices))
    return jax.devices()[0]


def load_pretrained(
    model_name: str,
    *,
    precision: Precision = Precision.FLOAT32,
    remat: bool = False,
    quantize: QuantRecipe | QuantScheme | str | None = None,
    eval_mode: bool = False,
    cache_dir: str | Path | None = None,
    force_download: bool = False,
    rngs: nnx.Rngs | None = None,
) -> BiRefNet:
    """Instantiate a registered pretrained :class:`BiRefNet` model and load its weights.

    Stages random parameter initialization, checkpoint loading, optional eval ``BatchNorm``
    folding/casting, and optional data-free analytical weight quantization on host CPU memory
    before transferring only the final compact state onto the active accelerator device.

    Args:
        model_name: Key in :data:`PRETRAINED_MODELS`.
        precision: Target compute precision.
        remat: Whether to enable activation checkpointing.
        quantize: Optional :class:`QuantRecipe`, :class:`QuantScheme`, or scheme name string
            applying data-free analytical weight quantization on CPU prior to device transfer.
        eval_mode: When ``True``, folds eval ``BatchNorm`` layers and pre-casts weights to
            ``precision`` in place on CPU before transferring to the accelerator.
        cache_dir: Optional cache root directory.
        force_download: Whether to bypass cached weights.
        rngs: Optional NNX RNG collection (defaults to ``nnx.Rngs(0)``).

    Returns:
        Initialized :class:`BiRefNet` with pretrained parameters loaded strictly.

    Raises:
        ValueError: If ``model_name`` is not in :data:`PRETRAINED_MODELS`.
    """
    if model_name not in PRETRAINED_MODELS:
        known = ", ".join(sorted(PRETRAINED_MODELS))
        msg = f"Unknown pretrained model '{model_name}'. Available: [{known}]."
        raise ValueError(msg)

    spec = PRETRAINED_MODELS[model_name]
    weights_path = download_weights(
        model_name,
        cache_dir=cache_dir,
        force_download=force_download,
    )
    config = replace(spec.config, precision=precision, remat=remat)
    target_device = _active_default_device()
    cpu_device = jax.devices("cpu")[0]

    with jax.default_device(cpu_device):
        model = BiRefNet(config, rngs=rngs if rngs is not None else nnx.Rngs(0))
        if weights_path.suffix == ".safetensors":
            state_dict = load_safetensors_state_dict(weights_path)
        else:
            state_dict = load_pytorch_state_dict(weights_path)
        load_birefnet_weights(model, state_dict, strict=True)
        del state_dict

        if quantize is not None:
            from birefnet_jax.quantize._recipes import (
                QuantRecipe,
                QuantScheme,
                quantize_model,
            )

            recipe = (
                quantize
                if isinstance(quantize, QuantRecipe)
                else QuantRecipe.birefnet_safe(scheme=QuantScheme(quantize))
            )
            model = quantize_model(model, recipe, inplace=True)
        elif eval_mode:
            prepare_eval_state(model, fold_bn=True, inplace=True)

    if target_device != cpu_device:
        graphdef, cpu_state = nnx.split(model)
        dev_state = jax.device_put(cpu_state, target_device)
        model = nnx.merge(graphdef, dev_state)

    return model
