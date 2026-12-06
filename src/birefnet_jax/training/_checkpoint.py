"""Orbax composite checkpointing for model, optimizer, EMA, RNG, and Grain iterators."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import grain
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx

if TYPE_CHECKING:
    from types import TracebackType

    from birefnet_jax.training._config import CheckpointConfig
    from birefnet_jax.training._state import BiRefNetTrainState


class TrainingCheckpointer:
    """Atomic, asynchronous Orbax composite checkpointer for BiRefNet training state.

    Saves and restores:
    - ``model``: full ``nnx.state(model)`` (``Param``, ``BatchStat``, and dropout RNG state).
    - ``optimizer``: full ``nnx.state(optimizer)`` (Optax moments and step counters).
    - ``ema``: optional shadow EMA ``nnx.State`` when EMA is enabled.
    - ``data_iter``: optional Grain ``DatasetIterator`` via ``grain.checkpoint``.
    - ``meta``: JSON metadata carrying ``step`` and outer ``rng_key`` data.

    Args:
        config: Frozen :class:`CheckpointConfig`.
    """

    def __init__(self, config: CheckpointConfig) -> None:
        self.config = config
        self.directory = Path(config.directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        options = ocp.CheckpointManagerOptions(
            max_to_keep=config.max_to_keep,
            save_interval_steps=config.save_interval_steps,
            enable_async_checkpointing=config.enable_async,
        )
        self._manager = ocp.CheckpointManager(self.directory, options=options)

    def __enter__(self) -> TrainingCheckpointer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def latest_step(self) -> int | None:
        """Latest committed checkpoint step on disk, or ``None`` if empty."""
        return self._manager.latest_step()

    def all_steps(self) -> list[int]:
        """Sorted list of all committed checkpoint steps on disk."""
        return sorted(self._manager.all_steps())

    def should_save(self, step: int) -> bool:
        """Return whether ``step`` satisfies the configured save interval."""
        return self._manager.should_save(step)

    def wait_until_finished(self) -> None:
        """Block until any asynchronous Orbax background save completes."""
        self._manager.wait_until_finished()

    def close(self) -> None:
        """Flush pending saves and close the underlying Orbax manager."""
        self._manager.wait_until_finished()
        self._manager.close()

    def save(
        self,
        step: int,
        train_state: BiRefNetTrainState,
        data_iter: grain.DatasetIterator[Any] | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Save a composite checkpoint at ``step``.

        Args:
            step: Optimization step number.
            train_state: Live :class:`BiRefNetTrainState`.
            data_iter: Optional Grain iterator to checkpoint alongside model state.
            force: Save even if ``step`` is not on ``save_interval_steps``.

        Returns:
            ``True`` if a checkpoint save was initiated, ``False`` otherwise.
        """
        key_data = np.asarray(jax.random.key_data(train_state.rng_key), dtype=np.uint32).tolist()
        composite_kwargs: dict[str, Any] = {
            "model": ocp.args.StandardSave(nnx.state(train_state.model)),
            "optimizer": ocp.args.StandardSave(nnx.state(train_state.optimizer)),
            "meta": ocp.args.JsonSave({"step": step, "rng_key_data": key_data}),
        }
        if train_state.ema_state is not None:
            composite_kwargs["ema"] = ocp.args.StandardSave(train_state.ema_state)
        if data_iter is not None:
            composite_kwargs["data_iter"] = grain.checkpoint.CheckpointSave(data_iter)

        return self._manager.save(
            step=step,
            args=ocp.args.Composite(**composite_kwargs),
            force=force,
        )

    def restore(
        self,
        train_state: BiRefNetTrainState,
        data_iter: grain.DatasetIterator[Any] | None = None,
        *,
        step: int | None = None,
    ) -> int:
        """Restore a composite checkpoint into ``train_state`` (and optional ``data_iter``).

        Args:
            train_state: Target :class:`BiRefNetTrainState` updated in-place.
            data_iter: Optional Grain iterator restored in-place.
            step: Explicit step to restore; defaults to :attr:`latest_step`.

        Returns:
            Restored step number (``0`` if no checkpoint exists when ``step is None``).

        Raises:
            FileNotFoundError: If an explicit ``step`` was requested that does not exist.
        """
        target_step = self.latest_step if step is None else step
        if target_step is None:
            return 0
        if target_step not in self.all_steps():
            msg = f"Checkpoint step {target_step} not found in '{self.directory}'."
            raise FileNotFoundError(msg)

        composite_kwargs: dict[str, Any] = {
            "model": ocp.args.StandardRestore(nnx.state(train_state.model)),
            "optimizer": ocp.args.StandardRestore(nnx.state(train_state.optimizer)),
            "meta": ocp.args.JsonRestore(),
        }
        if train_state.ema_state is not None:
            composite_kwargs["ema"] = ocp.args.StandardRestore(train_state.ema_state)
        if data_iter is not None:
            composite_kwargs["data_iter"] = grain.checkpoint.CheckpointRestore(data_iter)

        restored = self._manager.restore(
            step=target_step,
            args=ocp.args.Composite(**composite_kwargs),
        )

        nnx.update(train_state.model, restored["model"])
        nnx.update(train_state.optimizer, restored["optimizer"])
        if train_state.ema_state is not None and "ema" in restored:
            train_state.ema_state = restored["ema"]

        meta = restored["meta"]
        restored_step = int(meta.get("step", target_step))
        train_state.step = restored_step
        if "rng_key_data" in meta:
            key_arr = jnp.asarray(meta["rng_key_data"], dtype=jnp.uint32)
            train_state.rng_key = jax.random.wrap_key_data(key_arr)
        return restored_step
