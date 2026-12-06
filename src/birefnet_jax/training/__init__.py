"""End-to-end JAX AI Stack training pipeline for BiRefNet-JAX.

Canonical import path: ``birefnet_jax.training``.
"""

from birefnet_jax.training._checkpoint import (
    GrainIteratorCheckpointable,
    TrainingCheckpointer,
)
from birefnet_jax.training._config import (
    BiRefNetTrainConfig,
    CheckpointConfig,
    EMAConfig,
    LRScheduleType,
    OptimizerConfig,
    build_lr_schedule,
    build_optimizer_tx,
    load_train_config,
    resolve_finetune_loss_config,
)
from birefnet_jax.training._ema import (
    apply_ema_state,
    effective_ema_decay,
    ema_model,
    init_ema_state,
    update_ema_state,
)
from birefnet_jax.training._sharding import DataParallelMesh, create_data_parallel_sharding
from birefnet_jax.training._state import BiRefNetTrainState, create_train_state
from birefnet_jax.training._steps import (
    TrainStepMetrics,
    birefnet_train_step,
    evaluate_birefnet,
    evaluate_birefnet_step,
)
from birefnet_jax.training._trainer import TrainResult, train_birefnet

__all__ = [
    "BiRefNetTrainConfig",
    "BiRefNetTrainState",
    "CheckpointConfig",
    "DataParallelMesh",
    "EMAConfig",
    "GrainIteratorCheckpointable",
    "LRScheduleType",
    "OptimizerConfig",
    "TrainResult",
    "TrainStepMetrics",
    "TrainingCheckpointer",
    "apply_ema_state",
    "birefnet_train_step",
    "build_lr_schedule",
    "build_optimizer_tx",
    "create_data_parallel_sharding",
    "create_train_state",
    "effective_ema_decay",
    "ema_model",
    "evaluate_birefnet",
    "evaluate_birefnet_step",
    "init_ema_state",
    "load_train_config",
    "resolve_finetune_loss_config",
    "train_birefnet",
    "update_ema_state",
]
