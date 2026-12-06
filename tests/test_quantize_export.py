"""Tests for Qwix quantization, StableHLO/PJRT export, compilation cache, and benchmarking."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from birefnet_jax.backbones import SwinConfig
from birefnet_jax.models import (
    BackboneName,
    BiRefNet,
    BiRefNetConfig,
    DecoderAttentionType,
    MultiScaleInputMode,
    SqueezeBlockType,
)
from birefnet_jax.quantize import (
    BenchmarkResult,
    PjrtBundleMetadata,
    QuantExecution,
    QuantRecipe,
    UnsupportedQuantizationError,
    benchmark_model,
    enable_compilation_cache,
    export_pjrt_bundle,
    export_stablehlo,
    load_exported,
    qat_model,
    quantize_model,
    save_exported,
    trace_to,
)


class _TinyConvNet(nnx.Module):
    """Compact conv+linear NHWC model for fast quantization tests."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.conv1 = nnx.Conv(3, 8, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.conv2 = nnx.Conv(8, 8, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.head = nnx.Linear(8, 1, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = nnx.relu(self.conv1(x))
        h = nnx.relu(self.conv2(h))
        return self.head(h)


def _make_tiny_birefnet() -> BiRefNet:
    swin = SwinConfig(embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 1, 2, 2), window_size=4)
    cfg = BiRefNetConfig(
        backbone=BackboneName.SWIN_V1_T,
        backbone_config=swin,
        mul_scl_ipt=MultiScaleInputMode.NONE,
        cxt_num=0,
        dec_att=DecoderAttentionType.ASPP,
        squeeze_block=SqueezeBlockType.BASIC_DEC_BLK_X1,
        dec_ipt=False,
        ms_supervision=False,
        out_ref=False,
    )
    return BiRefNet(cfg, rngs=nnx.Rngs(3))


def test_quantize_model_recipes_non_intrusive_and_gpu_constraints() -> None:
    model = _TinyConvNet(rngs=nnx.Rngs(0))
    orig_leaves = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(nnx.state(model, nnx.Param))]

    sample = jax.random.normal(jax.random.key(1), (1, 16, 16, 3), dtype=jnp.float32)
    ref_out = np.asarray(model(sample))

    # W8A8_INT8 AUTO works on GPU (falls back cleanly to simulated fake-quant).
    q_int8 = quantize_model(model, QuantRecipe.w8a8_int8(execution=QuantExecution.AUTO), sample)
    out_int8 = np.asarray(q_int8(sample))
    assert out_int8.shape == ref_out.shape
    assert bool(np.all(np.isfinite(out_int8)))
    assert float(np.mean(np.abs(out_int8 - ref_out))) < 0.25

    # W8_INT8 AUTO and W8A8_FP8 AUTO both succeed with finite bounded outputs.
    q_w8 = quantize_model(model, QuantRecipe.w8_int8(execution=QuantExecution.AUTO), sample)
    out_w8 = np.asarray(q_w8(sample))
    assert bool(np.all(np.isfinite(out_w8)))

    q_fp8 = quantize_model(model, QuantRecipe.w8a8_fp8(execution=QuantExecution.AUTO), sample)
    out_fp8 = np.asarray(q_fp8(sample))
    assert bool(np.all(np.isfinite(out_fp8)))
    assert float(np.mean(np.abs(out_fp8 - ref_out))) < 0.25

    # W8_INT8 INTEGER raises UnsupportedQuantizationError.
    with pytest.raises(UnsupportedQuantizationError):
        quantize_model(model, QuantRecipe.w8_int8(execution=QuantExecution.INTEGER), sample)

    # On GPU, W8A8_INT8 INTEGER raises UnsupportedQuantizationError; on CPU it succeeds.
    if jax.devices()[0].platform == "gpu":
        with pytest.raises(UnsupportedQuantizationError):
            quantize_model(model, QuantRecipe.w8a8_int8(execution=QuantExecution.INTEGER), sample)

    cpu_device = jax.devices("cpu")[0]
    with jax.default_device(cpu_device):
        cpu_model = _TinyConvNet(rngs=nnx.Rngs(0))
        cpu_sample = jax.device_put(sample, cpu_device)
        q_cpu_int8 = quantize_model(
            cpu_model,
            QuantRecipe.w8a8_int8(execution=QuantExecution.INTEGER),
            cpu_sample,
        )
        out_cpu = np.asarray(q_cpu_int8(cpu_sample))
        assert bool(np.all(np.isfinite(out_cpu)))

    # Verify original model was not mutated by any quantization call.
    after_leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(model, nnx.Param))]
    for before, after in zip(orig_leaves, after_leaves, strict=True):
        np.testing.assert_array_equal(before, after)


def test_qat_model_supports_value_and_grad() -> None:
    model = _TinyConvNet(rngs=nnx.Rngs(5))
    sample = jax.random.normal(jax.random.key(6), (2, 16, 16, 3), dtype=jnp.float32)
    target = jnp.ones((2, 16, 16, 1), dtype=jnp.float32)

    q_train = qat_model(model, QuantRecipe.w8a8_int8(), sample)

    def loss_fn(m: _TinyConvNet) -> jax.Array:
        return jnp.mean((m(sample) - target) ** 2)

    loss_val, grads = nnx.value_and_grad(loss_fn)(q_train)
    assert bool(jnp.isfinite(loss_val))
    grad_leaves = jax.tree.leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
    assert any(float(jnp.linalg.norm(g)) > 0.0 for g in grad_leaves)


def test_stablehlo_and_pjrt_bundle_export_roundtrip(tmp_path: Path) -> None:
    model = _make_tiny_birefnet()
    sample = jax.random.normal(jax.random.key(9), (1, 32, 32, 3), dtype=jnp.float32)
    expected = np.asarray(model(sample, train=False).preds[-1])

    # StableHLO FlatBuffers save/load roundtrip.
    exported = export_stablehlo(model, height=32, width=32, platforms=("cpu", "cuda"))
    artifact_path = save_exported(exported, tmp_path / "birefnet.stablehlo")
    assert artifact_path.is_file()
    assert artifact_path.stat().st_size > 0

    reloaded = load_exported(artifact_path)
    actual = np.asarray(reloaded.call(sample))
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)

    # Raw PJRT AOT bundle export (const_args == 0 and pjrt_ifrt header stripped).
    bundle_dir = tmp_path / "pjrt_bundle"
    meta = export_pjrt_bundle(
        model,
        bundle_dir,
        height=32,
        width=32,
        model_name="tiny_birefnet",
    )
    assert meta.const_args == 0
    assert meta.stripped_ifrt_header_bytes > 0
    assert meta.input_shape == (1, 32, 32, 3)
    assert meta.output_shape == (1, 32, 32, 1)

    exec_path = bundle_dir / meta.executable_filename
    meta_path = bundle_dir / "metadata.json"
    assert exec_path.is_file()
    assert meta_path.is_file()

    pjrt_bytes = exec_path.read_bytes()
    assert len(pjrt_bytes) == meta.executable_bytes
    assert len(pjrt_bytes) > 0
    assert b"pjrt_ifrt" not in pjrt_bytes[:64]

    loaded_meta = PjrtBundleMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
    assert loaded_meta == meta


def test_compilation_cache_benchmark_and_xprof_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "cache_root"
    monkeypatch.setenv("BIREFNET_JAX_CACHE_DIR", str(cache_root))
    resolved = enable_compilation_cache()
    assert resolved == (cache_root / "xla_cache").resolve()
    assert resolved.is_dir()

    model = _TinyConvNet(rngs=nnx.Rngs(11))
    sample = jnp.ones((2, 16, 16, 3), dtype=jnp.float32)

    bench = benchmark_model(model, sample, warmup=1, runs=3)
    assert isinstance(bench, BenchmarkResult)
    assert bench.min_ms > 0.0
    assert bench.min_ms <= bench.median_ms <= bench.max_ms
    assert bench.throughput_fps > 0.0
    assert bench.input_shape == (2, 16, 16, 3)

    trace_dir = tmp_path / "xprof_trace"
    with trace_to(trace_dir) as yielded_dir:
        assert yielded_dir == trace_dir.resolve()
        jax.block_until_ready(model(sample))
    assert trace_dir.is_dir()
