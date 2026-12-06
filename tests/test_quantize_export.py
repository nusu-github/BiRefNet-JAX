"""Tests for Qwix quantization, StableHLO/Orbax/PJRT export, compilation cache, and benchmarking."""

import importlib.metadata
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from birefnet_jax.backbones import SwinConfig, SwinTransformer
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
    OrbaxServingMetadata,
    PjrtBundleMetadata,
    QuantExecution,
    QuantizationEvalReport,
    QuantRecipe,
    QuantScheme,
    UnsupportedQuantizationError,
    benchmark_model,
    enable_compilation_cache,
    evaluate_quantization_quality,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    extract_serving_state,
    load_exported,
    load_orbax_serving_bundle,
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


class _IOSensitiveConvNet(nnx.Module):
    """Small NHWC network exposing ``patch_embed``, ``body``, and ``conv_out1`` submodules."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.patch_embed = nnx.Conv(3, 8, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.body = nnx.Conv(8, 8, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.conv_out1 = nnx.Conv(8, 1, kernel_size=(1, 1), padding="SAME", rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = nnx.relu(self.patch_embed(x))
        h = nnx.relu(self.body(h))
        return self.conv_out1(h)


def _make_tiny_birefnet(seed: int = 3) -> BiRefNet:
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
    return BiRefNet(cfg, rngs=nnx.Rngs(seed))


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


def test_exclude_modules_keeps_io_layers_fp_and_quantizes_body() -> None:
    cpu_device = jax.devices("cpu")[0]
    safe_recipe = QuantRecipe.birefnet_safe(
        scheme=QuantScheme.W8A8_INT8,
        execution=QuantExecution.INTEGER,
    )

    # 1. Native integer PTQ on CPU: excluded layers stay plain FP jax.Array while body is QArray.
    with jax.default_device(cpu_device):
        birefnet = _make_tiny_birefnet(seed=4)
        sample_br = jax.random.normal(jax.random.key(4), (1, 32, 32, 3), dtype=jnp.float32)
        q_birefnet = quantize_model(birefnet, safe_recipe, sample_br)

        assert isinstance(q_birefnet.bb, SwinTransformer)
        patch_kernel = q_birefnet.bb.patch_embed.proj.kernel[...]
        head_kernel = q_birefnet.decoder.conv_out1.kernel[...]
        body_kernel = q_birefnet.decoder.decoder_block1.conv_out.kernel[...]

        assert isinstance(patch_kernel, jax.Array)
        assert isinstance(head_kernel, jax.Array)
        assert not isinstance(body_kernel, jax.Array)
        assert type(body_kernel).__name__ == "WithAux"
        assert bool(jnp.all(jnp.isfinite(q_birefnet(sample_br, train=False).preds[-1])))

    # 2. Simulated ODML PTQ: excluded layers create zero quant_stats while body collects them.
    io_net = _IOSensitiveConvNet(rngs=nnx.Rngs(10))
    sample = jax.random.normal(jax.random.key(10), (1, 16, 16, 3), dtype=jnp.float32)
    q_sim = quantize_model(
        io_net,
        QuantRecipe.birefnet_safe(
            scheme=QuantScheme.W8A8_INT8,
            execution=QuantExecution.SIMULATED,
        ),
        sample,
        calibration_inputs=(sample,),
    )
    assert "conv_general_dilated0_lhs" not in vars(q_sim.patch_embed)
    assert "conv_general_dilated0_lhs" not in vars(q_sim.conv_out1)
    assert "conv_general_dilated0_lhs" in vars(q_sim.body)
    assert isinstance(vars(q_sim.body)["conv_general_dilated0_lhs"], nnx.Variable)

    # 3. Excluding all paths leaves model bit-for-bit identical to FP reference.
    q_none = quantize_model(
        io_net,
        QuantRecipe.w8a8_int8(execution=QuantExecution.SIMULATED, exclude_modules=(".*",)),
        sample,
    )
    np.testing.assert_array_equal(np.asarray(q_none(sample)), np.asarray(io_net(sample)))

    # 4. Invalid exclusion regex fails fast at recipe construction.
    with pytest.raises(ValueError, match="Invalid exclude_modules regex"):
        QuantRecipe(exclude_modules=("[unterminated",))


def test_calibration_passes_and_quantization_quality_report() -> None:
    model = _IOSensitiveConvNet(rngs=nnx.Rngs(20))
    cal_inputs = tuple(
        jax.random.normal(jax.random.key(seed), (1, 16, 16, 3), dtype=jnp.float32)
        for seed in (21, 22, 23)
    )
    recipe = QuantRecipe.birefnet_safe(
        scheme=QuantScheme.W8A8_INT8,
        execution=QuantExecution.SIMULATED,
    )

    q_model = quantize_model(model, recipe, cal_inputs[0], calibration_inputs=cal_inputs)

    # Calibration ran all 3 samples and froze quant_stats against further drift.
    body_stat = vars(q_model.body)["conv_general_dilated0_lhs"].get_value()
    assert int(body_stat["count"]) == 3

    eval_inputs = (
        jax.random.normal(jax.random.key(30), (2, 16, 16, 3), dtype=jnp.float32),
        jax.random.normal(jax.random.key(31), (1, 16, 16, 3), dtype=jnp.float32),
    )
    report = evaluate_quantization_quality(model, q_model, eval_inputs)
    assert isinstance(report, QuantizationEvalReport)
    assert report.num_samples == 3
    assert np.isfinite(report.mae)
    assert 0.0 <= report.mae < 0.1
    assert report.mae <= report.max_abs_diff <= 1.0
    assert 0.8 <= report.mask_iou <= 1.0

    # Stats must remain frozen after evaluation passes.
    body_stat_after = vars(q_model.body)["conv_general_dilated0_lhs"].get_value()
    assert int(body_stat_after["count"]) == 3

    # Self-comparison invariant: identical model achieves zero error and perfect IoU.
    perfect = evaluate_quantization_quality(model, model, eval_inputs)
    assert perfect.mae == 0.0
    assert perfect.max_abs_diff == 0.0
    assert perfect.mask_iou == 1.0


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


def test_stablehlo_orbax_and_pjrt_bundle_export_roundtrip(tmp_path: Path) -> None:
    model = _make_tiny_birefnet(seed=3)
    sample = jax.random.normal(jax.random.key(9), (1, 32, 32, 3), dtype=jnp.float32)
    expected = np.asarray(model(sample, train=False).preds[-1])

    # 1. StableHLO FlatBuffers save/load roundtrip with default platforms including "tpu".
    exported = export_stablehlo(model, height=32, width=32)
    assert "tpu" in exported.platforms
    assert set(exported.platforms) == {"cpu", "cuda", "tpu"}

    artifact_path = save_exported(exported, tmp_path / "birefnet.stablehlo")
    assert artifact_path.is_file()
    assert artifact_path.stat().st_size > 0

    reloaded = load_exported(artifact_path)
    actual = np.asarray(reloaded.call(sample))
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)

    # 2. Stateless Orbax + StableHLO serving bundle roundtrip & zero-re-export weight swap.
    orbax_dir = tmp_path / "orbax_serving_bundle"
    orbax_meta = export_orbax_serving_bundle(
        model,
        orbax_dir,
        height=32,
        width=32,
        model_name="tiny_birefnet",
    )
    assert orbax_meta.platforms == ("cpu", "cuda", "tpu")
    assert orbax_meta.input_shape == (1, 32, 32, 3)
    assert orbax_meta.output_shape == (1, 32, 32, 1)
    assert orbax_meta.jax_version == jax.__version__
    assert orbax_meta.stablehlo_bytes > 0
    assert orbax_meta.num_weight_tensors > 0
    assert (orbax_dir / orbax_meta.stablehlo_filename).is_file()
    assert (orbax_dir / orbax_meta.weights_dirname).is_dir()
    assert (orbax_dir / "metadata.json").is_file()

    loaded_exported, loaded_weights, loaded_orbax_meta = load_orbax_serving_bundle(orbax_dir)
    assert loaded_orbax_meta == orbax_meta
    assert isinstance(loaded_weights, nnx.State)
    actual_orbax = np.asarray(loaded_exported.call(loaded_weights, sample))
    np.testing.assert_allclose(actual_orbax, expected, atol=1e-4, rtol=1e-4)

    # Swap weights from a distinct BiRefNet instance without re-exporting StableHLO.
    model2 = _make_tiny_birefnet(seed=77)
    expected2 = np.asarray(model2(sample, train=False).preds[-1])
    assert float(np.max(np.abs(expected - expected2))) > 1e-3
    swapped_weights = extract_serving_state(model2)
    actual_swapped = np.asarray(loaded_exported.call(swapped_weights, sample))
    np.testing.assert_allclose(actual_swapped, expected2, atol=1e-4, rtol=1e-4)

    # Verify OrbaxServingMetadata JSON roundtrip.
    parsed_orbax_meta = OrbaxServingMetadata.from_dict(
        json.loads((orbax_dir / "metadata.json").read_text(encoding="utf-8"))
    )
    assert parsed_orbax_meta == orbax_meta

    # 3. Raw PJRT AOT bundle export (const_args == 0, pjrt_ifrt stripped, versions recorded).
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
    assert meta.jax_version == jax.__version__
    assert meta.jaxlib_version == importlib.metadata.version("jaxlib")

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


def test_export_pjrt_bundle_private_api_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _TinyConvNet(rngs=nnx.Rngs(12))

    class _FakeCompiledMissingParams:
        def runtime_executable(self) -> object:
            return None

    class _FakeLoweredMissingParams:
        def compile(self) -> _FakeCompiledMissingParams:
            return _FakeCompiledMissingParams()

    orig_jit = jax.jit

    def _patched_jit_missing_params(fn: object, *args: object, **kwargs: object) -> object:
        wrapped = orig_jit(fn, *args, **kwargs)  # type: ignore[arg-type]
        if getattr(fn, "__name__", "") == "call":

            class _Proxy:
                def lower(self, *_a: object, **_kw: object) -> _FakeLoweredMissingParams:
                    return _FakeLoweredMissingParams()

            return _Proxy()
        return wrapped

    monkeypatch.setattr(jax, "jit", _patched_jit_missing_params)
    with pytest.raises(RuntimeError, match="export_orbax_serving_bundle"):
        export_pjrt_bundle(model, tmp_path / "broken_pjrt", height=16, width=16)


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
