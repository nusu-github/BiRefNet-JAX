"""Training state container and initializer for BiRefNet-JAX."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import jax
from flax import nnx

from birefnet_jax.models import BiRefNet
from birefnet_jax.training._config import BiRefNetTrainConfig, build_optimizer_tx
from birefnet_jax.training._ema import init_ema_state
from birefnet_jax.weights import (
    load_birefnet_weights,
    load_pytorch_state_dict,
    load_safetensors_state_dict,
)

if TYPE_CHECKING:
    from birefnet_jax.training._sharding import DataParallelMesh


@dataclass(slots=True)
class BiRefNetTrainState:
    """Mutable container holding live BiRefNet training objects.

    Attributes:
        model: Live :class:`BiRefNet` module (parameters, ``BatchStat``, and dropout RNGs).
        optimizer: Flax ``nnx.Optimizer`` tracking Optax state over ``nnx.Param``.
        ema_state: Optional deep-copied shadow EMA state of ``Param`` and ``BatchStat``.
        step: Completed optimization step count.
        rng_key: Explicit PRNG key for outer training-loop randomness.
    """

    model: BiRefNet
    optimizer: nnx.Optimizer[BiRefNet]
    ema_state: nnx.State | None
    step: int
    rng_key: jax.Array


def create_train_state(
    config: BiRefNetTrainConfig,
    *,
    sharding: DataParallelMesh | None = None,
) -> BiRefNetTrainState:
    """Initialize model, optional pretrained weights, optimizer, EMA, and replicated sharding.

    Args:
        config: Frozen :class:`BiRefNetTrainConfig`.
        sharding: Optional :class:`DataParallelMesh` onto which model, optimizer,
            and EMA arrays are replicated.

    Returns:
        Initialized :class:`BiRefNetTrainState` at ``step=0``.
    """
    rng_key = jax.random.key(config.seed)
    model_key, dropout_key, loop_key = jax.random.split(rng_key, 3)
    rngs = nnx.Rngs(params=model_key, dropout=dropout_key)

    model = BiRefNet(config.model, rngs=rngs)

    if config.pretrained_weights is not None:
        weights_path = Path(config.pretrained_weights)
        if weights_path.suffix == ".safetensors":
            state_dict = load_safetensors_state_dict(weights_path)
        else:
            state_dict = load_pytorch_state_dict(weights_path)
        load_birefnet_weights(model, state_dict, strict=True)

    tx = build_optimizer_tx(config.optimizer, total_steps=config.num_steps)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    ema_state: nnx.State | None = init_ema_state(model) if config.ema.enabled else None

    if sharding is not None:
        sharding.replicate_module(model)
        sharding.replicate_module(optimizer)
        if ema_state is not None:
            ema_state = sharding.replicate_state(ema_state)

    return BiRefNetTrainState(
        model=model,
        optimizer=optimizer,
        ema_state=ema_state,
        step=0,
        rng_key=loop_key,
    )
