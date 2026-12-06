"""SPMD data-parallel sharding utilities built on ``jax.sharding.Mesh``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import jax
import numpy as np
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class DataParallelMesh:
    """1D data-parallel SPMD mesh sharding batches across devices and replicating state.

    Attributes:
        mesh: Underlying ``jax.sharding.Mesh`` over the selected accelerator devices.
        axis_name: Name of the data-parallel mesh axis (default ``"data"``).
        replicated: ``NamedSharding`` replicating arrays identically across all devices.
        batch_sharded: ``NamedSharding`` partitioning leading axis 0 across ``axis_name``.
    """

    mesh: Mesh
    axis_name: str
    replicated: NamedSharding
    batch_sharded: NamedSharding

    @property
    def num_devices(self) -> int:
        """Number of devices participating in this mesh."""
        return len(self.mesh.devices)

    def replicate_state(self, pytree: T) -> T:
        """Place every array leaf of ``pytree`` onto :attr:`replicated` sharding."""
        return jax.device_put(pytree, self.replicated)

    def replicate_module(self, module: Any) -> None:
        """Replicate all variable arrays inside an NNX module or optimizer in-place."""
        state = nnx.state(module)
        sharded = self.replicate_state(state)
        nnx.update(module, sharded)

    def shard_batch(self, batch: dict[str, Any]) -> dict[str, jax.Array]:
        """Convert batch arrays to device-sharded ``jax.Array``s partitioned along axis 0.

        Raises:
            ValueError: If any array's leading batch dimension is not divisible by
                :attr:`num_devices`.
        """
        n_dev = self.num_devices
        sharded: dict[str, jax.Array] = {}
        for key, value in batch.items():
            arr = jax.numpy.asarray(value)
            if arr.ndim == 0:
                sharded[key] = jax.device_put(arr, self.replicated)
                continue
            if arr.shape[0] % n_dev != 0:
                msg = (
                    f"Batch tensor '{key}' leading dimension ({arr.shape[0]}) "
                    f"must be divisible by mesh device count ({n_dev})."
                )
                raise ValueError(msg)
            sharded[key] = jax.device_put(arr, self.batch_sharded)
        return sharded


def create_data_parallel_sharding(
    devices: Sequence[Any] | None = None,
    *,
    axis_name: str = "data",
) -> DataParallelMesh:
    """Create a 1D :class:`DataParallelMesh` over ``devices`` (defaults to ``jax.devices()``).

    Works uniformly on single-GPU setups, multi-GPU nodes, and simulated multi-device CPU
    environments (``XLA_FLAGS=--xla_force_host_platform_device_count=N``).

    Args:
        devices: Optional explicit device sequence; defaults to ``jax.devices()``.
        axis_name: Mesh axis name for batch sharding.

    Returns:
        Configured :class:`DataParallelMesh`.

    Raises:
        ValueError: If ``devices`` is empty.
    """
    dev_list = list(jax.devices() if devices is None else devices)
    if not dev_list:
        msg = "At least one JAX device is required to create a DataParallelMesh."
        raise ValueError(msg)
    mesh = Mesh(np.array(dev_list), axis_names=(axis_name,))
    return DataParallelMesh(
        mesh=mesh,
        axis_name=axis_name,
        replicated=NamedSharding(mesh, PartitionSpec()),
        batch_sharded=NamedSharding(mesh, PartitionSpec(axis_name)),
    )
