"""Shared pytest configuration and fixtures for upstream PyTorch parity tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from birefnet_jax.weights import download_weights

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
WEIGHTS_DIR = REPO_ROOT / "weights"


@pytest.fixture(scope="session")
def weights_dir() -> Path:
    """Return the gitignored repository ``weights/`` directory."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return WEIGHTS_DIR


@pytest.fixture(scope="session")
def birefnet_lite_weights_path(weights_dir: Path) -> Path:
    """Download (or reuse cached) official ``ZhengPeng7/BiRefNet_lite`` weights."""
    return download_weights("BiRefNet_lite", cache_dir=weights_dir)
