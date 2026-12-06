"""High-level BiRefNet training loop orchestrating Grain, Orbax, EMA, XProf, and evaluation."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from birefnet_jax.data import build_segmentation_dataset
from birefnet_jax.training._checkpoint import TrainingCheckpointer
from birefnet_jax.training._config import BiRefNetTrainConfig, resolve_finetune_loss_config
from birefnet_jax.training._ema import effective_ema_decay
from birefnet_jax.training._sharding import DataParallelMesh, create_data_parallel_sharding
from birefnet_jax.training._state import BiRefNetTrainState, create_train_state
from birefnet_jax.training._steps import (
    TrainStepMetrics,
    birefnet_train_step,
    evaluate_birefnet,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import grain
    import numpy as np

    from birefnet_jax.losses import SegmentationMetrics


@dataclass(slots=True)
class TrainResult:
    """Summary returned by :func:`train_birefnet`.

    Attributes:
        final_step: Last completed optimization step.
        loss_history: List of ``(step, total_loss)`` pairs recorded during training.
        eval_history: List of ``(step, SegmentationMetrics)`` validation snapshots.
        last_checkpoint_step: Latest step saved via Orbax, or ``None`` if unsaved.
        train_state: Final :class:`BiRefNetTrainState` after training completes.
    """

    final_step: int
    loss_history: list[tuple[int, float]]
    eval_history: list[tuple[int, SegmentationMetrics]]
    last_checkpoint_step: int | None
    train_state: BiRefNetTrainState


def train_birefnet(
    config: BiRefNetTrainConfig,
    *,
    train_source: grain.sources.RandomAccessDataSource[dict[str, np.ndarray]] | None = None,
    val_source: grain.sources.RandomAccessDataSource[dict[str, np.ndarray]] | None = None,
    train_state: BiRefNetTrainState | None = None,
    sharding: DataParallelMesh | None = None,
    step_callback: Callable[[int, TrainStepMetrics], None] | None = None,
    trace_dir: str | Path | None = None,
) -> TrainResult:
    """Train :class:`BiRefNet` end-to-end with Grain data, donated JIT steps, EMA, and Orbax v1.

    Supports deterministic resume from the latest Orbax v1 composite checkpoint (restoring
    model params + BatchStats + dropout RNGs, optimizer moments, EMA state, and Grain
    iterator position) and XProf step-level profiling via ``jax.profiler.StepTraceAnnotation``.

    Args:
        config: Frozen :class:`BiRefNetTrainConfig`.
        train_source: Optional custom Grain data source overriding ``config.train_data`` paths.
        val_source: Optional custom Grain data source overriding ``config.val_data`` paths.
        train_state: Optional pre-initialized :class:`BiRefNetTrainState`.
        sharding: Optional :class:`DataParallelMesh` (defaults to all available devices).
        step_callback: Optional callback invoked after each step with ``(step, metrics)``.
        trace_dir: Optional directory path to capture an XProf trace via
            ``jax.profiler.trace`` around the training loop.

    Returns:
        :class:`TrainResult` containing loss/eval history and final :class:`BiRefNetTrainState`.

    Raises:
        ValueError: If ``config.train_data`` is ``None``.
    """
    if config.train_data is None:
        msg = "config.train_data must be provided to run train_birefnet."
        raise ValueError(msg)

    mesh = sharding if sharding is not None else create_data_parallel_sharding()
    state = train_state if train_state is not None else create_train_state(config, sharding=mesh)

    train_dataset = build_segmentation_dataset(config.train_data, source=train_source)
    train_iter = iter(train_dataset)

    val_dataset = (
        build_segmentation_dataset(config.val_data, source=val_source)
        if config.val_data is not None
        else None
    )

    loss_history: list[tuple[int, float]] = []
    eval_history: list[tuple[int, SegmentationMetrics]] = []
    last_ckpt_step: int | None = None

    with ExitStack() as stack:
        checkpointer = stack.enter_context(TrainingCheckpointer(config.checkpoint))
        if config.checkpoint.resume and checkpointer.latest_step is not None:
            restored_step = checkpointer.restore(state, data_iter=train_iter)
            last_ckpt_step = restored_step

        if trace_dir is not None:
            trace_path = Path(trace_dir)
            trace_path.mkdir(parents=True, exist_ok=True)
            stack.enter_context(jax.profiler.trace(str(trace_path)))

        start_step = state.step
        for step in range(start_step + 1, config.num_steps + 1):
            with jax.profiler.StepTraceAnnotation("train", step_num=step):
                try:
                    raw_batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_dataset)
                    raw_batch = next(train_iter)

                sharded_batch = mesh.shard_batch(raw_batch)
                step_loss_cfg = resolve_finetune_loss_config(
                    config.loss,
                    step=step - 1,
                    total_steps=config.num_steps,
                    finetune_last_epochs=config.finetune_last_epochs,
                    steps_per_epoch=config.steps_per_epoch,
                    is_matting=config.matting_task,
                )
                ema_decay = (
                    effective_ema_decay(config.ema, step)
                    if config.ema.enabled
                    else jnp.array(0.0, dtype=jnp.float32)
                )

                metrics, next_ema = birefnet_train_step(
                    state.model,
                    state.optimizer,
                    state.ema_state,
                    sharded_batch["image"],
                    sharded_batch["mask"],
                    loss_config=step_loss_cfg,
                    ema_decay=ema_decay,
                )
                state.ema_state = next_ema
                state.step = step
                loss_val = float(metrics.total_loss)
                loss_history.append((step, loss_val))

            if step_callback is not None:
                step_callback(step, metrics)

            if (
                val_dataset is not None
                and config.eval_interval_steps > 0
                and (step % config.eval_interval_steps == 0 or step == config.num_steps)
            ):
                val_metrics = evaluate_birefnet(
                    state.model,
                    iter(val_dataset),
                    max_batches=config.eval_max_batches,
                    use_ema_state=state.ema_state,
                    sharding=mesh,
                )
                eval_history.append((step, val_metrics))

            if (checkpointer.should_save(step) or step == config.num_steps) and checkpointer.save(
                step, state, data_iter=train_iter, force=(step == config.num_steps)
            ):
                last_ckpt_step = step

        checkpointer.wait_until_finished()

    return TrainResult(
        final_step=state.step,
        loss_history=loss_history,
        eval_history=eval_history,
        last_checkpoint_step=last_ckpt_step,
        train_state=state,
    )
