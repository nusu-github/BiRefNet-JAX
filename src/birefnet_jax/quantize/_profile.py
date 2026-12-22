"""Persistent XLA compilation cache, latency benchmarking, and XProf tracing utilities."""

import os
import statistics
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import jax
from flax import nnx
from jax.experimental.compilation_cache import compilation_cache

from birefnet_jax.models import BiRefNet, BiRefNetOutput
from birefnet_jax.models._birefnet import prepare_eval_state

_CACHE_ENV_VAR = "BIREFNET_JAX_CACHE_DIR"


def enable_compilation_cache(cache_dir: str | Path | None = None) -> Path:
    """Enable JAX's persistent on-disk XLA compilation cache.

    Defaults to ``$BIREFNET_JAX_CACHE_DIR/xla_cache`` when ``BIREFNET_JAX_CACHE_DIR`` is set,
    otherwise ``~/.cache/birefnet_jax/xla_cache``.

    Args:
        cache_dir: Optional explicit cache directory path.

    Returns:
        Resolved directory path passed to ``compilation_cache.set_cache_dir``.
    """
    if cache_dir is not None:
        resolved = Path(cache_dir).expanduser().resolve()
    else:
        env_root = os.environ.get(_CACHE_ENV_VAR)
        base = Path(env_root).expanduser() if env_root else Path.home() / ".cache" / "birefnet_jax"
        resolved = (base / "xla_cache").resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    compilation_cache.set_cache_dir(str(resolved))
    return resolved


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Latency and throughput statistics measured for a compiled model forward pass."""

    warmup_runs: int
    timed_runs: int
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    throughput_fps: float
    input_shape: tuple[int, ...]
    dtype: str
    device: str
    compile_ms: float = 0.0


def benchmark_model(
    model: nnx.Module,
    sample_input: jax.Array,
    *,
    warmup: int = 3,
    runs: int = 10,
) -> BenchmarkResult:
    """Benchmark JIT-compiled eval-mode latency and throughput of an NNX model.

    Follows the 5 JAX microbenchmarking invariants: pre-places ``sample_input`` on the target
    device before timing, isolates first-call XLA compilation + execution into ``compile_ms``,
    stabilizes clocks with untimed warmup iterations, annotates timed runs with
    ``jax.profiler.StepTraceAnnotation``, and synchronizes every iteration via
    ``jax.block_until_ready``.

    Args:
        model: Flax NNX model to benchmark.
        sample_input: Batched input array of shape ``(B, ...)``.
        warmup: Number of untimed warmup iterations to compile and stabilize clocks (``>= 1``).
        runs: Number of timed iterations (``>= 1``).

    Returns:
        :class:`BenchmarkResult` containing millisecond latency percentiles, ``compile_ms``,
        and FPS throughput.
    """
    if warmup < 1:
        msg = f"warmup must be >= 1, got {warmup}."
        raise ValueError(msg)
    if runs < 1:
        msg = f"runs must be >= 1, got {runs}."
        raise ValueError(msg)

    device = jax.devices()[0]
    placed_input = jax.device_put(sample_input)
    jax.block_until_ready(placed_input)

    is_birefnet = isinstance(model, BiRefNet)
    graphdef, state = prepare_eval_state(model)

    @jax.jit
    def step(st: nnx.State, x: jax.Array) -> jax.Array:
        m = nnx.merge(graphdef, st)
        out = m(x, train=False) if is_birefnet else m(x)  # type: ignore[operator]
        if isinstance(out, BiRefNetOutput):
            return out.preds[-1]
        return out

    t_compile = time.perf_counter()
    jax.block_until_ready(step(state, placed_input))
    compile_ms = (time.perf_counter() - t_compile) * 1000.0

    for _ in range(warmup - 1):
        jax.block_until_ready(step(state, placed_input))

    latencies_ms: list[float] = []
    for run_idx in range(runs):
        t0 = time.perf_counter()
        with jax.profiler.StepTraceAnnotation("benchmark", step_num=run_idx):
            out = step(state, placed_input)
            jax.block_until_ready(out)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = statistics.fmean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    min_ms = min(latencies_ms)
    max_ms = max(latencies_ms)
    batch_size = placed_input.shape[0] if placed_input.ndim > 0 else 1
    fps = float(batch_size) / (mean_ms / 1000.0) if mean_ms > 0.0 else float("inf")

    return BenchmarkResult(
        warmup_runs=warmup,
        timed_runs=runs,
        mean_ms=mean_ms,
        median_ms=median_ms,
        min_ms=min_ms,
        max_ms=max_ms,
        throughput_fps=fps,
        input_shape=tuple(placed_input.shape),
        dtype=str(placed_input.dtype),
        device=f"{device.platform}:{device.device_kind}",
        compile_ms=compile_ms,
    )


@contextmanager
def trace_to(logdir: str | Path) -> Generator[Path]:
    """Context manager recording a JAX/XProf performance trace into ``logdir``.

    Args:
        logdir: Output directory where XProf trace files will be written.

    Yields:
        Resolved path to ``logdir``.
    """
    resolved = Path(logdir).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    with jax.profiler.trace(str(resolved)):
        yield resolved
