"""Orbax v1 composite checkpointing for model, optimizer, EMA, RNG, and Grain iterators."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from etils import epath
from flax import nnx
from orbax.checkpoint.experimental import v1 as ocp_v1

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from types import TracebackType

    import grain

    from birefnet_jax.training._config import CheckpointConfig
    from birefnet_jax.training._state import BiRefNetTrainState


def _normalize_checkpoint_dir(raw: epath.PathLike) -> epath.Path:
    """Convert ``raw`` to an ``etils.epath.Path``, resolving local filesystem paths only."""
    path = epath.Path(raw)
    if "://" in str(path):
        return path
    return path.resolve()


class GrainIteratorCheckpointable:
    """Orbax v1 ``StatefulCheckpointable`` adapter for Grain ``DatasetIterator`` instances.

    Snapshots ``iterator.get_state()`` synchronously on the training thread during save,
    then persists per-process JSON state asynchronously inside Orbax's atomic checkpoint
    directory so background saves never race with subsequent ``next(iterator)`` calls.

    Args:
        iterator: Live Grain ``DatasetIterator`` to save or restore in-place.
    """

    def __init__(self, iterator: grain.DatasetIterator[Any]) -> None:
        self._iterator = iterator

    @staticmethod
    def _state_filename() -> str:
        return f"process_{jax.process_index()}-of-{jax.process_count()}.json"

    async def save(self, directory: Any) -> Awaitable[None]:
        """Snapshot iterator state synchronously and write it asynchronously."""
        raw_state = self._iterator.get_state()
        if isinstance(raw_state, bytes):
            payload = raw_state.decode("utf-8")
            is_bytes = True
        else:
            payload = json.dumps(raw_state, indent=2)
            is_bytes = False
        filename = self._state_filename()
        envelope = json.dumps({"format": "bytes" if is_bytes else "json", "payload": payload})

        async def _background_save() -> None:
            out_dir = await directory.await_creation()
            target = out_dir / filename
            await asyncio.to_thread(target.write_text, envelope)

        return _background_save()

    async def load(self, directory: Any) -> Awaitable[None]:
        """Read per-process iterator state and restore it in-place."""
        filename = self._state_filename()

        async def _background_load() -> None:
            target = directory / filename
            if not await asyncio.to_thread(target.exists):
                msg = f"Grain iterator checkpoint file not found: {target}"
                raise FileNotFoundError(msg)
            raw_text = await asyncio.to_thread(target.read_text)
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "format" in parsed and "payload" in parsed:
                state: Any = (
                    parsed["payload"].encode("utf-8")
                    if parsed["format"] == "bytes"
                    else json.loads(parsed["payload"])
                )
            else:
                state = parsed
            self._iterator.set_state(state)
            start_prefetch = getattr(self._iterator, "start_prefetch", None)
            if callable(start_prefetch):
                start_prefetch()

        return _background_load()


class TrainingCheckpointer:
    """Atomic, asynchronous Orbax v1 composite checkpointer for BiRefNet training state.

    Saves and restores:
    - ``model``: full ``nnx.state(model)`` (``Param``, ``BatchStat``, and dropout RNG state).
    - ``optimizer``: full ``nnx.state(optimizer)`` (Optax moments and step counters).
    - ``ema``: optional shadow EMA ``nnx.State`` when EMA is enabled.
    - ``data_iter``: optional Grain ``DatasetIterator`` via :class:`GrainIteratorCheckpointable`.
    - ``meta``: JSON metadata carrying ``step`` and outer ``rng_key`` data.

    Args:
        config: Frozen :class:`CheckpointConfig`.
    """

    def __init__(self, config: CheckpointConfig) -> None:
        self.config = config
        self.directory = _normalize_checkpoint_dir(config.directory)
        self.directory.mkdir(parents=True, exist_ok=True)

        registry = ocp_v1.handlers.local_registry()
        registry.add(ocp_v1.handlers.JsonHandler, checkpointable_name="meta")

        context = ocp_v1.Context()
        context.array.saving = ocp_v1.options.ArrayOptions.Saving(use_ocdbt=config.use_ocdbt)
        context.checkpointables.registry = registry

        save_policy = cast(
            "ocp_v1.training.save_decision_policies.SaveDecisionPolicy",
            ocp_v1.training.save_decision_policies.FixedIntervalPolicy(config.save_interval_steps),
        )
        preservation_policy = cast(
            "ocp_v1.training.preservation_policies.PreservationPolicy",
            ocp_v1.training.preservation_policies.LatestN(config.max_to_keep),
        )
        self._checkpointer = ocp_v1.training.Checkpointer(
            self.directory,
            context=context,
            save_decision_policy=save_policy,
            preservation_policy=preservation_policy,
        )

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
        latest = self._checkpointer.latest
        return None if latest is None else latest.step

    def all_steps(self) -> list[int]:
        """Sorted list of all committed checkpoint steps on disk."""
        return [ckpt.step for ckpt in self._checkpointer.checkpoints]

    def should_save(self, step: int) -> bool:
        """Return whether ``step`` satisfies the configured save interval."""
        return self._checkpointer.should_save(step)

    def wait_until_finished(self) -> None:
        """Block until any asynchronous Orbax background save completes."""
        self._checkpointer.wait()

    def close(self) -> None:
        """Flush pending saves and close the underlying Orbax v1 checkpointer."""
        self._checkpointer.wait()
        self._checkpointer.close()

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
        checkpointables: dict[str, Any] = {
            "model": nnx.state(train_state.model),
            "optimizer": nnx.state(train_state.optimizer),
            "meta": {"step": step, "rng_key_data": key_data},
        }
        if train_state.ema_state is not None:
            checkpointables["ema"] = train_state.ema_state
        if data_iter is not None:
            checkpointables["data_iter"] = GrainIteratorCheckpointable(data_iter)

        if self.config.enable_async:
            response = self._checkpointer.save_checkpointables_async(
                step=step,
                checkpointables=checkpointables,
                force=force,
            )
            return response is not None
        return self._checkpointer.save_checkpointables(
            step=step,
            checkpointables=checkpointables,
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

        def _to_abstract_leaf(leaf: Any) -> Any:
            if isinstance(leaf, jax.Array):
                return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding)
            return leaf

        abstract_checkpointables: dict[str, Any] = {
            "model": jax.tree.map(_to_abstract_leaf, nnx.state(train_state.model)),
            "optimizer": jax.tree.map(_to_abstract_leaf, nnx.state(train_state.optimizer)),
            "meta": None,
        }
        if train_state.ema_state is not None:
            abstract_checkpointables["ema"] = jax.tree.map(_to_abstract_leaf, train_state.ema_state)
        if data_iter is not None:
            abstract_checkpointables["data_iter"] = GrainIteratorCheckpointable(data_iter)

        restored = self._checkpointer.load_checkpointables(
            step=target_step,
            abstract_checkpointables=abstract_checkpointables,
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
