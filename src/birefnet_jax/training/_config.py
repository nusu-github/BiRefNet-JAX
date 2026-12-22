"""Typed training configuration dataclasses, Optax builders, and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import jax
import optax
import yaml

from birefnet_jax.data import AugmentConfig, SegmentationDatasetConfig
from birefnet_jax.losses import PixLossConfig
from birefnet_jax.models import (
    BackboneName,
    BiRefNetConfig,
    DecoderAttentionType,
    DecoderBlockType,
    DecoderChannelsInter,
    MultiScaleInputMode,
    SqueezeBlockType,
    birefnet_swin_l_config,
)
from birefnet_jax.types import Precision


class LRScheduleType(StrEnum):
    """Supported learning-rate schedules."""

    CONSTANT = "constant"
    COSINE = "cosine"
    MULTISTEP = "multistep"


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    """AdamW optimizer, schedule, clipping, and backbone LR/freeze policy.

    Attributes:
        learning_rate: Base peak learning rate for decoder parameters.
        weight_decay: Decoupled AdamW weight decay coefficient.
        b1: Adam first-moment decay factor.
        b2: Adam second-moment decay factor.
        eps: Numerical stability denominator in AdamW.
        schedule: Learning-rate schedule family (``CONSTANT``, ``COSINE``, or ``MULTISTEP``).
        warmup_steps: Linear warmup steps from ``0`` to ``learning_rate``.
        min_lr_ratio: Final cosine LR ratio relative to ``learning_rate``.
        decay_milestones: Step indices at which ``MULTISTEP`` decays LR by ``decay_rate``.
        decay_rate: Multiplicative LR decay factor at each milestone.
        grad_clip_norm: Global gradient L2 norm clip threshold; ``None`` disables clipping.
        grad_accum_steps: Micro-batch gradient accumulation steps via ``optax.MultiSteps``
            (``1`` updates every step).
        backbone_lr_scale: Multiplier on ``learning_rate`` for backbone (``bb.*``) parameters.
        freeze_backbone: When ``True``, freezes all ``bb.*`` parameters via ``optax.set_to_zero``.
    """

    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    schedule: LRScheduleType = LRScheduleType.COSINE
    warmup_steps: int = 0
    min_lr_ratio: float = 0.01
    decay_milestones: tuple[int, ...] = ()
    decay_rate: float = 0.5
    grad_clip_norm: float | None = 1.0
    grad_accum_steps: int = 1
    backbone_lr_scale: float = 1.0
    freeze_backbone: bool = False

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            msg = f"learning_rate must be positive, got {self.learning_rate}."
            raise ValueError(msg)
        if self.weight_decay < 0.0:
            msg = f"weight_decay must be non-negative, got {self.weight_decay}."
            raise ValueError(msg)
        if self.warmup_steps < 0:
            msg = f"warmup_steps must be non-negative, got {self.warmup_steps}."
            raise ValueError(msg)
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            msg = f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}."
            raise ValueError(msg)
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0.0:
            msg = f"grad_clip_norm must be positive or None, got {self.grad_clip_norm}."
            raise ValueError(msg)
        if self.grad_accum_steps < 1:
            msg = f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}."
            raise ValueError(msg)
        if self.backbone_lr_scale < 0.0:
            msg = f"backbone_lr_scale must be non-negative, got {self.backbone_lr_scale}."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class EMAConfig:
    """Exponential Moving Average (EMA) tracking configuration.

    Attributes:
        enabled: Whether to maintain an EMA shadow copy of model state.
        decay: Target EMA decay rate in ``[0, 1)``.
        warmup_steps: Optional warmup steps ramping effective decay from ``0`` to ``decay``.
    """

    enabled: bool = True
    decay: float = 0.999
    warmup_steps: int = 0

    def __post_init__(self) -> None:
        if not (0.0 <= self.decay < 1.0):
            msg = f"EMA decay must be in [0, 1), got {self.decay}."
            raise ValueError(msg)
        if self.warmup_steps < 0:
            msg = f"EMA warmup_steps must be non-negative, got {self.warmup_steps}."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class CheckpointConfig:
    """Orbax v1 composite checkpointing configuration.

    Attributes:
        directory: Target directory managed by ``orbax.checkpoint.experimental.v1``.
        save_interval_steps: Save cadence in optimization steps.
        max_to_keep: Maximum number of checkpoints retained on disk.
        enable_async: Whether Orbax writes checkpoints asynchronously in background threads.
        resume: Whether :func:`train_birefnet` restores from the latest checkpoint when present.
        use_ocdbt: Whether Orbax uses the OCDBT array storage format (can be disabled for
            small models where B+tree merge overhead is unnecessary).
    """

    directory: str | Path = "checkpoints"
    save_interval_steps: int = 500
    max_to_keep: int = 3
    enable_async: bool = True
    resume: bool = True
    use_ocdbt: bool = True

    def __post_init__(self) -> None:
        if self.save_interval_steps <= 0:
            msg = f"save_interval_steps must be positive, got {self.save_interval_steps}."
            raise ValueError(msg)
        if self.max_to_keep <= 0:
            msg = f"max_to_keep must be positive, got {self.max_to_keep}."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class BiRefNetTrainConfig:
    """Top-level frozen configuration for BiRefNet-JAX training runs.

    Attributes:
        model: :class:`BiRefNetConfig` (including ``precision`` and ``remat``).
        loss: Base :class:`PixLossConfig` weights for multi-scale pixel and GDT supervision.
        optimizer: :class:`OptimizerConfig` for AdamW, schedule, clipping, and backbone LR/freeze.
        ema: :class:`EMAConfig` for shadow EMA tracking.
        checkpoint: :class:`CheckpointConfig` for Orbax composite checkpointing.
        train_data: Optional Grain :class:`SegmentationDatasetConfig` for training batches.
        val_data: Optional Grain :class:`SegmentationDatasetConfig` for validation batches.
        num_steps: Total number of optimization steps.
        eval_interval_steps: Validation cadence in steps (``0`` disables periodic evaluation).
        eval_max_batches: Optional cap on validation batches per evaluation run.
        log_interval_steps: Logging cadence in steps.
        seed: Global deterministic seed for model initialization and RNG state.
        finetune_last_epochs: Number of final epochs using upstream high-res fine-tuning loss
            weight decay (``0`` disables; negative values like ``-20`` follow upstream convention
            and are treated identically to ``abs(finetune_last_epochs)``).
        steps_per_epoch: Step count defining one epoch for ``finetune_last_epochs``.
        matting_task: Whether to use the matting-specific fine-tuning loss-weight schedule.
        pretrained_weights: Optional path to a ``.safetensors`` or ``.pth`` checkpoint to initialize
            weights before training (ignored when resuming from an Orbax checkpoint).
    """

    model: BiRefNetConfig = field(default_factory=birefnet_swin_l_config)
    loss: PixLossConfig = field(default_factory=PixLossConfig.dis5k)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    train_data: SegmentationDatasetConfig | None = None
    val_data: SegmentationDatasetConfig | None = None
    num_steps: int = 1000
    eval_interval_steps: int = 200
    eval_max_batches: int | None = None
    log_interval_steps: int = 50
    seed: int = 7
    finetune_last_epochs: int = 0
    steps_per_epoch: int = 100
    matting_task: bool = False
    pretrained_weights: str | Path | None = None

    def __post_init__(self) -> None:
        if self.num_steps <= 0:
            msg = f"num_steps must be positive, got {self.num_steps}."
            raise ValueError(msg)
        if self.eval_interval_steps < 0:
            msg = f"eval_interval_steps must be non-negative, got {self.eval_interval_steps}."
            raise ValueError(msg)
        if self.log_interval_steps < 0:
            msg = f"log_interval_steps must be non-negative, got {self.log_interval_steps}."
            raise ValueError(msg)
        if self.steps_per_epoch <= 0:
            msg = f"steps_per_epoch must be positive, got {self.steps_per_epoch}."
            raise ValueError(msg)


def build_lr_schedule(
    config: OptimizerConfig,
    total_steps: int,
    *,
    lr_scale: float = 1.0,
) -> optax.Schedule:
    """Build an Optax learning-rate schedule from :class:`OptimizerConfig`."""
    peak_lr = config.learning_rate * lr_scale
    total = max(1, total_steps)
    warmup = min(config.warmup_steps, max(0, total - 1))

    if config.schedule is LRScheduleType.CONSTANT:
        if warmup > 0:
            return optax.join_schedules(
                schedules=[
                    optax.linear_schedule(0.0, peak_lr, warmup),
                    optax.constant_schedule(peak_lr),
                ],
                boundaries=[warmup],
            )
        return optax.constant_schedule(peak_lr)

    if config.schedule is LRScheduleType.COSINE:
        decay_steps = max(1, total - warmup)
        if warmup > 0:
            return optax.warmup_cosine_decay_schedule(
                init_value=0.0,
                peak_value=peak_lr,
                warmup_steps=warmup,
                decay_steps=total,
                end_value=peak_lr * config.min_lr_ratio,
            )
        return optax.cosine_decay_schedule(
            init_value=peak_lr,
            decay_steps=decay_steps,
            alpha=config.min_lr_ratio,
        )

    # MULTISTEP
    milestones = sorted(m for m in config.decay_milestones if m > 0)
    scales: dict[int, float] = dict.fromkeys(milestones, config.decay_rate)
    base: optax.Schedule = optax.piecewise_constant_schedule(
        init_value=peak_lr,
        boundaries_and_scales=scales,
    )
    if warmup > 0:
        return optax.join_schedules(
            schedules=[optax.linear_schedule(0.0, peak_lr, warmup), base],
            boundaries=[warmup],
        )
    return base


def _label_backbone_vs_decoder(params: Any) -> Any:
    """Label each parameter leaf as ``'backbone'`` if under ``bb.*``, else ``'decoder'``."""

    def _label_leaf(path: tuple[Any, ...], _leaf: Any) -> str:
        if path:
            first = getattr(path[0], "key", str(path[0]))
            if first == "bb":
                return "backbone"
        return "decoder"

    return jax.tree_util.tree_map_with_path(_label_leaf, params)


def _make_adamw_chain(
    config: OptimizerConfig,
    schedule: optax.Schedule,
) -> optax.GradientTransformation:
    transforms: list[optax.GradientTransformation] = []
    if config.grad_clip_norm is not None:
        transforms.append(optax.clip_by_global_norm(config.grad_clip_norm))
    transforms.append(
        optax.adamw(
            learning_rate=schedule,
            b1=config.b1,
            b2=config.b2,
            eps=config.eps,
            weight_decay=config.weight_decay,
        )
    )
    return optax.chain(*transforms)


def build_optimizer_tx(
    config: OptimizerConfig,
    total_steps: int,
) -> optax.GradientTransformation:
    """Construct a declarative Optax transformation supporting backbone freeze, LR scaling,
    and gradient accumulation.

    Uses ``optax.multi_transform`` to partition ``bb.*`` parameters from decoder
    parameters without mutating module state or manually masking gradients, and wraps
    with ``optax.MultiSteps`` when ``config.grad_accum_steps > 1``.
    """
    effective_steps = max(1, total_steps // config.grad_accum_steps)
    decoder_sched = build_lr_schedule(config, effective_steps, lr_scale=1.0)
    decoder_tx = _make_adamw_chain(config, decoder_sched)

    if config.freeze_backbone:
        backbone_tx: optax.GradientTransformation = optax.set_to_zero()
        tx: optax.GradientTransformation = optax.multi_transform(
            {"backbone": backbone_tx, "decoder": decoder_tx},
            _label_backbone_vs_decoder,
        )
    elif config.backbone_lr_scale != 1.0:
        bb_sched = build_lr_schedule(config, effective_steps, lr_scale=config.backbone_lr_scale)
        backbone_tx = _make_adamw_chain(config, bb_sched)
        tx = optax.multi_transform(
            {"backbone": backbone_tx, "decoder": decoder_tx},
            _label_backbone_vs_decoder,
        )
    else:
        tx = decoder_tx

    if config.grad_accum_steps > 1:
        return optax.MultiSteps(
            tx, every_k_schedule=config.grad_accum_steps
        ).gradient_transformation()
    return tx


def resolve_finetune_loss_config(
    base: PixLossConfig,
    *,
    step: int,
    total_steps: int,
    finetune_last_epochs: int,
    steps_per_epoch: int,
    is_matting: bool = False,
) -> PixLossConfig:
    """Apply upstream BiRefNet high-resolution fine-tuning loss-weight decay for final epochs.

    Matches ``_references/BiRefNet/train.py`` lines 213-222 purely without mutating ``base``:
    - During epochs before the fine-tuning window, returns ``base`` unchanged.
    - Inside the final ``abs(finetune_last_epochs)`` epochs, decays loss weights geometrically
      by the number of fine-tuning epochs elapsed (``n >= 1``):
      - Matting: ``mse *= 0.9**n``, ``ssim *= 0.9**n`` (keeping ``mae`` constant).
      - Standard (DIS/General): ``bce = 0.0``, ``iou *= 0.5**n``, ``mae *= 0.9**n``.
    """
    ft_epochs = abs(finetune_last_epochs)
    if ft_epochs == 0:
        return base
    total_epochs = max(1, (total_steps + steps_per_epoch - 1) // steps_per_epoch)
    current_epoch = (step // steps_per_epoch) + 1
    start_epoch = total_epochs - ft_epochs + 1
    if current_epoch < start_epoch:
        return base

    elapsed = current_epoch - start_epoch + 1
    if is_matting:
        return replace(
            base,
            mse=base.mse * (0.9**elapsed),
            ssim=base.ssim * (0.9**elapsed),
        )
    return replace(
        base,
        bce=0.0,
        iou=base.iou * (0.5**elapsed),
        mae=base.mae * (0.9**elapsed),
    )


def _parse_model_config(raw: dict[str, Any]) -> BiRefNetConfig:
    kwargs: dict[str, Any] = dict(raw)
    if "backbone" in kwargs:
        kwargs["backbone"] = BackboneName(kwargs["backbone"])
    if "mul_scl_ipt" in kwargs:
        kwargs["mul_scl_ipt"] = MultiScaleInputMode(kwargs["mul_scl_ipt"])
    if "dec_att" in kwargs:
        kwargs["dec_att"] = DecoderAttentionType(kwargs["dec_att"])
    if "squeeze_block" in kwargs:
        kwargs["squeeze_block"] = SqueezeBlockType(kwargs["squeeze_block"])
    if "dec_blk" in kwargs:
        kwargs["dec_blk"] = DecoderBlockType(kwargs["dec_blk"])
    if "dec_channels_inter" in kwargs:
        kwargs["dec_channels_inter"] = DecoderChannelsInter(kwargs["dec_channels_inter"])
    if "precision" in kwargs:
        kwargs["precision"] = Precision(kwargs["precision"])
    return BiRefNetConfig(**kwargs)


def _parse_dataset_config(raw: dict[str, Any]) -> SegmentationDatasetConfig:
    kwargs: dict[str, Any] = dict(raw)
    if "augment" in kwargs and isinstance(kwargs["augment"], dict):
        aug = dict(kwargs["augment"])
        if "image_size" in aug and isinstance(aug["image_size"], list):
            aug["image_size"] = (int(aug["image_size"][0]), int(aug["image_size"][1]))
        if "mean" in aug and isinstance(aug["mean"], list):
            aug["mean"] = tuple(float(v) for v in aug["mean"])
        if "std" in aug and isinstance(aug["std"], list):
            aug["std"] = tuple(float(v) for v in aug["std"])
        kwargs["augment"] = AugmentConfig(**aug)
    return SegmentationDatasetConfig(**kwargs)


def _parse_optimizer_config(raw: dict[str, Any]) -> OptimizerConfig:
    kwargs: dict[str, Any] = dict(raw)
    if "schedule" in kwargs:
        kwargs["schedule"] = LRScheduleType(kwargs["schedule"])
    if "decay_milestones" in kwargs and isinstance(kwargs["decay_milestones"], list):
        kwargs["decay_milestones"] = tuple(int(x) for x in kwargs["decay_milestones"])
    return OptimizerConfig(**kwargs)


def load_train_config(yaml_path: str | Path) -> BiRefNetTrainConfig:
    """Load and validate a :class:`BiRefNetTrainConfig` from a YAML file.

    Args:
        yaml_path: Path to a YAML training configuration file.

    Returns:
        Validated frozen :class:`BiRefNetTrainConfig`.

    Raises:
        FileNotFoundError: If ``yaml_path`` does not exist.
        ValueError: If the YAML root is not a mapping or contains invalid values.
    """
    path = Path(yaml_path)
    if not path.is_file():
        msg = f"Training config file not found: {path}"
        raise FileNotFoundError(msg)

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        msg = f"Expected YAML root mapping in '{path}', got {type(raw).__name__}."
        raise ValueError(msg)

    kwargs: dict[str, Any] = dict(raw)
    if "model" in kwargs and isinstance(kwargs["model"], dict):
        kwargs["model"] = _parse_model_config(kwargs["model"])
    if "loss" in kwargs and isinstance(kwargs["loss"], dict):
        kwargs["loss"] = PixLossConfig(**kwargs["loss"])
    if "optimizer" in kwargs and isinstance(kwargs["optimizer"], dict):
        kwargs["optimizer"] = _parse_optimizer_config(kwargs["optimizer"])
    if "ema" in kwargs and isinstance(kwargs["ema"], dict):
        kwargs["ema"] = EMAConfig(**kwargs["ema"])
    if "checkpoint" in kwargs and isinstance(kwargs["checkpoint"], dict):
        kwargs["checkpoint"] = CheckpointConfig(**kwargs["checkpoint"])
    if "train_data" in kwargs and isinstance(kwargs["train_data"], dict):
        kwargs["train_data"] = _parse_dataset_config(kwargs["train_data"])
    if "val_data" in kwargs and isinstance(kwargs["val_data"], dict):
        kwargs["val_data"] = _parse_dataset_config(kwargs["val_data"])
    return BiRefNetTrainConfig(**kwargs)
