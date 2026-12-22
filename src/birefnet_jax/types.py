"""Domain tensor types and compute precision enums for BiRefNet-JAX.

Canonical import path: ``birefnet_jax.types``.
"""

from enum import StrEnum

import jax.numpy as jnp
from jax import Array
from jaxtyping import Float

type ImageNHWC = Float[Array, "batch height width channels"]
type MaskNHWC = Float[Array, "batch height width 1"]
type MultiScaleMaskNHWC = Float[Array, "batch _ _ 1"]
type ImageHWC = Float[Array, "height width channels"]
type PRNGKey = Array


class Precision(StrEnum):
    """Floating-point compute precision for accelerator execution."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"

    def to_dtype(self) -> jnp.dtype:
        """Convert this precision enum to the corresponding ``jax.numpy`` dtype."""
        return _PRECISION_TO_DTYPE[self]


_PRECISION_TO_DTYPE: dict[Precision, jnp.dtype] = {
    Precision.FLOAT32: jnp.dtype(jnp.float32),
    Precision.FLOAT16: jnp.dtype(jnp.float16),
    Precision.BFLOAT16: jnp.dtype(jnp.bfloat16),
}

__all__ = [
    "ImageHWC",
    "ImageNHWC",
    "MaskNHWC",
    "MultiScaleMaskNHWC",
    "PRNGKey",
    "Precision",
]
