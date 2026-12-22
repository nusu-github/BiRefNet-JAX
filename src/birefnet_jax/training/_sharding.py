"""SPMD data-parallel sharding utilities built on ``jax.make_mesh`` and Explicit Sharding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import jax
import numpy as np
from flax import nnx
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class DataParallelMesh:
    """1D data-parallel SPMD mesh sharding batches across devices and replicating state.

    Supports both single-host and multi-host JAX topologies, defaulting to JAX
    ``AxisType.Explicit`` sharding where array shardings are statically tracked as
    part of JAX's type system (``jax.typeof(x).sharding``).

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
        """Total number of devices participating in this mesh."""
        return self.mesh.size

    @property
    def num_local_devices(self) -> int:
        """Number of devices in this mesh addressable by the current JAX process."""
        local_ids = {d.id for d in jax.local_devices()}
        return sum(1 for d in self.mesh.devices.flat if d.id in local_ids)

    @property
    def is_explicit(self) -> bool:
        """Return ``True`` when the mesh uses ``AxisType.Explicit`` sharding."""
        return any(axis_type is AxisType.Explicit for axis_type in self.mesh.axis_types)

    def replicate_state(self, pytree: T) -> T:
        """Place every array leaf of ``pytree`` onto :attr:`replicated` sharding."""
        return jax.device_put(pytree, self.replicated)

    def replicate_module(self, module: Any) -> None:
        """Replicate all variable arrays inside an NNX module or optimizer in-place."""
        state = nnx.state(module)
        sharded = self.replicate_state(state)
        nnx.update(module, sharded)

    def shard_process_local_batch(self, batch: dict[str, Any]) -> dict[str, jax.Array]:
        """Form global sharded ``jax.Array``s from process-local host arrays.

        Uses ``jax.make_array_from_process_local_data`` so each host contributes its
        own local batch shard into a single global array partitioned along axis 0.

        Raises:
            ValueError: If any non-scalar array's leading dimension is not divisible by
                :attr:`num_local_devices`.
        """
        n_local = max(1, self.num_local_devices)
        sharded: dict[str, jax.Array] = {}
        for key, value in batch.items():
            local_arr = np.asarray(value)
            if local_arr.ndim == 0:
                sharded[key] = jax.make_array_from_process_local_data(self.replicated, local_arr)
                continue
            if local_arr.shape[0] % n_local != 0:
                msg = (
                    f"Process-local batch tensor '{key}' leading dimension ({local_arr.shape[0]}) "
                    f"must be divisible by local mesh device count ({n_local})."
                )
                raise ValueError(msg)
            sharded[key] = jax.make_array_from_process_local_data(self.batch_sharded, local_arr)
        return sharded

    def shard_batch(self, batch: dict[str, Any]) -> dict[str, jax.Array]:
        """Convert batch arrays to device-sharded ``jax.Array``s partitioned along axis 0.

        In multi-host runs (``jax.process_count() > 1``), delegates to
        :meth:`shard_process_local_batch` using ``jax.make_array_from_process_local_data``.
        In single-host runs, places global arrays onto :attr:`batch_sharded` via
        ``jax.device_put``.

        Raises:
            ValueError: If any array's leading batch dimension is not divisible by
                the participating device count.
        """
        if jax.process_count() > 1:
            return self.shard_process_local_batch(batch)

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
    explicit: bool = True,
) -> DataParallelMesh:
    """Create a 1D :class:`DataParallelMesh` via ``jax.make_mesh``.

    Works uniformly on single-GPU setups, multi-GPU nodes, multi-host TPU/GPU pods,
    and simulated multi-device CPU environments
    (``jax.config.update("jax_num_cpu_devices", N)`` or ``JAX_NUM_CPU_DEVICES=N``).

    Args:
        devices: Optional explicit device sequence; defaults to ``jax.devices()``.
        axis_name: Mesh axis name for batch sharding.
        explicit: When ``True`` (default), creates the mesh with ``AxisType.Explicit``;
            when ``False``, uses ``AxisType.Auto``.

    Returns:
        Configured :class:`DataParallelMesh`.

    Raises:
        ValueError: If ``devices`` is empty.
    """
    dev_list = list(jax.devices() if devices is None else devices)
    if not dev_list:
        msg = "At least one JAX device is required to create a DataParallelMesh."
        raise ValueError(msg)
    axis_type = AxisType.Explicit if explicit else AxisType.Auto
    mesh = jax.make_mesh(
        (len(dev_list),),
        (axis_name,),
        axis_types=(axis_type,),
        devices=dev_list,
    )
    return DataParallelMesh(
        mesh=mesh,
        axis_name=axis_name,
        replicated=NamedSharding(mesh, PartitionSpec()),
        batch_sharded=NamedSharding(mesh, PartitionSpec(axis_name)),
    )
