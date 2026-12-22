"""Pure-functional Exponential Moving Average (EMA) utilities for Flax NNX models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import nnx

if TYPE_CHECKING:
    from birefnet_jax.training._config import EMAConfig


def init_ema_state(model: nnx.Module) -> nnx.State:
    """Create a deep-copied EMA shadow state of all ``Param`` and ``BatchStat`` leaves.

    Every array leaf is copied via ``jnp.copy`` so EMA buffers never alias
    model parameters donated to ``nnx.jit(donate_argnames=...)``.

    Args:
        model: Flax NNX module to mirror.

    Returns:
        Deep-copied :class:`flax.nnx.State` holding ``Param`` and ``BatchStat`` arrays.
    """
    state = nnx.state(model, (nnx.Param, nnx.BatchStat))
    return jax.tree.map(jnp.copy, state)


def effective_ema_decay(config: EMAConfig, step: jax.Array | int) -> jax.Array:
    """Compute effective EMA decay at ``step``, applying optional warmup ramp.

    When ``config.warmup_steps > 0``, ramps effective decay via
    ``min(decay, (1 + step) / (warmup_steps + step))`` (matching standard ``timm`` /
    TensorFlow EMA warmup semantics; ``warmup_steps=10`` yields ``(1 + step) / (10 + step)``).
    """
    target = jnp.asarray(config.decay, dtype=jnp.float32)
    if config.warmup_steps <= 0:
        return target
    step_f = jnp.asarray(step, dtype=jnp.float32)
    warmup_f = jnp.asarray(float(config.warmup_steps), dtype=jnp.float32)
    ramp = (1.0 + step_f) / (warmup_f + step_f)
    return jnp.minimum(target, ramp)


def update_ema_state(
    ema_state: nnx.State,
    model: nnx.Module,
    *,
    decay: float | jax.Array,
) -> nnx.State:
    """Compute the next EMA state via ``decay * ema + (1 - decay) * current``.

    Floating-point leaves are exponentially smoothed; non-floating leaves (if any)
    are copied directly from ``model``.

    Args:
        ema_state: Current shadow EMA :class:`flax.nnx.State`.
        model: Live model containing updated ``Param`` and ``BatchStat`` leaves.
        decay: Scalar EMA decay rate in ``[0, 1)``.

    Returns:
        Updated :class:`flax.nnx.State` with matching structure and dtypes.
    """
    current_state = nnx.state(model, (nnx.Param, nnx.BatchStat))
    decay_arr = jnp.asarray(decay, dtype=jnp.float32)

    def _blend(ema_leaf: jax.Array, cur_leaf: jax.Array) -> jax.Array:
        if jnp.issubdtype(ema_leaf.dtype, jnp.floating):
            d = decay_arr.astype(ema_leaf.dtype)
            one_minus_d = jnp.asarray(1.0, dtype=ema_leaf.dtype) - d
            return d * ema_leaf + one_minus_d * cur_leaf.astype(ema_leaf.dtype)
        return cur_leaf

    return jax.tree.map(_blend, ema_state, current_state)


def apply_ema_state(model: nnx.Module, ema_state: nnx.State) -> None:
    """Overwrite ``model``'s ``Param`` and ``BatchStat`` leaves in-place from ``ema_state``.

    Copies arrays via ``jnp.copy`` to prevent buffer aliasing with ``ema_state``.
    """
    nnx.update(model, jax.tree.map(jnp.copy, ema_state))


def ema_model[M: nnx.Module](model: M, ema_state: nnx.State) -> M:
    """Return a cloned copy of ``model`` with ``ema_state`` applied (non-destructive).

    Args:
        model: Source Flax NNX module (left unmodified).
        ema_state: Shadow EMA :class:`flax.nnx.State` to install into the copy.

    Returns:
        New module instance of the same type holding EMA parameters and batch statistics.
    """
    graphdef, full_state = nnx.split(model)
    cloned: M = nnx.merge(graphdef, jax.tree.map(jnp.copy, full_state))
    apply_ema_state(cloned, ema_state)
    return cloned
