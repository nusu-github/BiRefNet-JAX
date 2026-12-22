"""Pytest configuration: virtual 8-CPU topology and strict JAX runtime guards."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import jax
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

_NUM_CPU_DEVICES = int(os.environ.get("JAX_NUM_CPU_DEVICES", "8"))
jax.config.update("jax_num_cpu_devices", _NUM_CPU_DEVICES)


@pytest.fixture(autouse=True)
def _strict_jax_tracer_and_prng_guards() -> Iterator[None]:
    """Catch leaked tracers and accidental PRNG key reuse across all tests."""
    with (
        jax.check_tracer_leaks(True),
        jax.debug_key_reuse(True),
    ):
        yield


@pytest.fixture
def strict_promotion_guards() -> Iterator[None]:
    """Enforce strict NumPy rank and dtype promotion on pure-JAX kernels and losses."""
    with (
        jax.numpy_rank_promotion("raise"),
        jax.numpy_dtype_promotion("strict"),
    ):
        yield
