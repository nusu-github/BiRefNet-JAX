"""Tests for data-free analytical Qwix quantization, memory compression, and serving exports."""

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
from birefnet_jax.models._deform_conv import can_fuse_conv_weights
from birefnet_jax.quantize import (
    BenchmarkResult,
    IreeBundleMetadata,
    LitertBundleMetadata,
    ModelMemoryReport,
    OrbaxServingMetadata,
    PjrtBundleMetadata,
    QuantExecution,
    QuantizationEvalReport,
    QuantRecipe,
    QuantScheme,
    StablehloBundleMetadata,
    UnsupportedQuantizationError,
    benchmark_model,
    enable_compilation_cache,
    estimate_model_bytes,
    evaluate_quantization_quality,
    export_iree_bundle,
    export_litert_bundle,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    export_stablehlo_bundle,
    extract_serving_state,
    load_exported,
    load_orbax_serving_bundle,
    qat_model,
    quantize_model,
    save_exported,
    trace_to,
)
from birefnet_jax.types import Precision


class _TinyConvNet(nnx.Module):
    """Compact conv+linear NHWC model for fast quantization tests."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.conv1 = nnx.Conv(3, 16, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.conv2 = nnx.Conv(16, 32, kernel_size=(3, 3), padding="SAME", rngs=rngs)
        self.head = nnx.Linear(32, 1, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = nnx.relu(self.conv1(x))
        h = nnx.relu(self.conv2(h))
        return self.head(h)


def _make_tiny_birefnet(
    seed: int = 3,
    *,
    precision: Precision = Precision.FLOAT32,
    deformable: bool = False,
) -> BiRefNet:
    swin = SwinConfig(
        embed_dim=32,
        depths=(1, 1, 1, 1),
        num_heads=(2, 2, 4, 4),
        window_size=4,
        precision=precision,
    )
    cfg = BiRefNetConfig(
        backbone=BackboneName.SWIN_V1_T,
        backbone_config=swin,
        mul_scl_ipt=MultiScaleInputMode.NONE,
        cxt_num=0,
        dec_att=(DecoderAttentionType.ASPP_DEFORMABLE if deformable else DecoderAttentionType.ASPP),
        squeeze_block=SqueezeBlockType.BASIC_DEC_BLK_X1,
        dec_ipt=True,
        ms_supervision=False,
        out_ref=False,
        precision=precision,
    )
    return BiRefNet(cfg, rngs=nnx.Rngs(seed))


def test_data_free_quantize_model_schemes_compression_and_data_independence() -> None:
    model = _make_tiny_birefnet(seed=4, precision=Precision.FLOAT16, deformable=True)
    orig_leaves = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(nnx.state(model, nnx.Param))]
    base_mem = estimate_model_bytes(model)
    assert isinstance(base_mem, ModelMemoryReport)
    assert base_mem.packed_bytes > 0

    eval_x = jax.random.normal(jax.random.key(1), (1, 64, 64, 3), dtype=jnp.float16)
    ref_out = np.asarray(model(eval_x, train=False).preds[-1], dtype=np.float32)

    # Zero-data quantization (sample_input=None) across all 5 analytical schemes.
    q_w8 = quantize_model(model, QuantRecipe.birefnet_safe(QuantScheme.W8_INT8))
    q_nf4 = quantize_model(
        model,
        QuantRecipe.birefnet_safe(QuantScheme.W4_NF4, group_size=32),
    )
    q_int4 = quantize_model(
        model,
        QuantRecipe.birefnet_safe(QuantScheme.W4_INT4, group_size=32),
    )
    q_w8a8 = quantize_model(model, QuantRecipe.birefnet_safe(QuantScheme.W8A8_INT8))
    q_fp8 = quantize_model(model, QuantRecipe.birefnet_safe(QuantScheme.W8A8_FP8))

    mem_w8 = estimate_model_bytes(q_w8)
    mem_nf4 = estimate_model_bytes(q_nf4)
    mem_int4 = estimate_model_bytes(q_int4)

    # Physical bit-packed memory compression invariants: 4-bit < 8-bit < FP32.
    assert mem_w8.packed_bytes < int(base_mem.packed_bytes * 0.40)
    assert mem_nf4.packed_bytes < int(base_mem.packed_bytes * 0.28)
    assert mem_int4.packed_bytes < mem_w8.packed_bytes
    assert "int8" in mem_w8.by_dtype
    assert "uint4" in mem_nf4.by_dtype
    assert "int4" in mem_int4.by_dtype

    for qm in (q_w8, q_nf4, q_int4, q_w8a8, q_fp8):
        out = np.asarray(qm(eval_x, train=False).preds[-1], dtype=np.float32)
        assert out.shape == ref_out.shape
        assert bool(np.all(np.isfinite(out)))

    report_w8 = evaluate_quantization_quality(model, q_w8, [eval_x])
    assert isinstance(report_w8, QuantizationEvalReport)
    assert report_w8.num_samples == 1
    assert 0.0 <= report_w8.mae < 0.02
    assert 0.90 <= report_w8.mask_iou <= 1.0

    # Strict data-independence invariant: passing wildly different dummy tensors vs None
    # must produce bit-for-bit identical quantized parameters and predictions.
    probe_a = jnp.full((1, 64, 64, 3), 123.0, dtype=jnp.float16)
    probe_b = jax.random.normal(jax.random.key(99), (2, 128, 128, 3), dtype=jnp.float16) * -77.0
    q_from_a = quantize_model(model, QuantRecipe.birefnet_safe(QuantScheme.W4_NF4), probe_a)
    q_from_b = quantize_model(model, QuantRecipe.birefnet_safe(QuantScheme.W4_NF4), probe_b)
    np.testing.assert_array_equal(
        np.asarray(q_from_a(eval_x, train=False).preds[-1]),
        np.asarray(q_from_b(eval_x, train=False).preds[-1]),
    )

    # Backend constraint invariants for execution="integer".
    small_net = _TinyConvNet(rngs=nnx.Rngs(0))
    small_x = jnp.ones((1, 16, 16, 3), dtype=jnp.float32)
    with pytest.raises(UnsupportedQuantizationError):
        quantize_model(small_net, QuantRecipe.w8_int8(execution=QuantExecution.INTEGER), small_x)
    with pytest.raises(UnsupportedQuantizationError):
        quantize_model(small_net, QuantRecipe.w4_nf4(execution=QuantExecution.INTEGER), small_x)
    if jax.devices()[0].platform == "gpu":
        with pytest.raises(UnsupportedQuantizationError):
            quantize_model(
                small_net,
                QuantRecipe.w8a8_int8(execution=QuantExecution.INTEGER),
                small_x,
            )

    cpu_device = jax.devices("cpu")[0]
    with jax.default_device(cpu_device):
        cpu_net = _TinyConvNet(rngs=nnx.Rngs(0))
        cpu_x = jax.device_put(small_x, cpu_device)
        q_cpu_int8 = quantize_model(
            cpu_net,
            QuantRecipe.w8a8_int8(execution=QuantExecution.INTEGER),
            cpu_x,
        )
        assert bool(np.all(np.isfinite(np.asarray(q_cpu_int8(cpu_x)))))

    # Non-mutation invariant: source model parameters remain bit-for-bit untouched.
    after_leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(model, nnx.Param))]
    for before, after in zip(orig_leaves, after_leaves, strict=True):
        np.testing.assert_array_equal(before, after)


def test_exclude_modules_keeps_sensitive_layers_fp_and_quantizes_body_and_deform() -> None:
    birefnet = _make_tiny_birefnet(seed=5, deformable=True)
    safe_recipe = QuantRecipe.birefnet_safe(scheme=QuantScheme.W4_NF4, group_size=16)
    q_birefnet = quantize_model(birefnet, safe_recipe)

    assert isinstance(q_birefnet.bb, SwinTransformer)
    patch_kernel = q_birefnet.bb.patch_embed.proj.kernel[...]
    head_kernel = q_birefnet.decoder.conv_out1.kernel[...]
    body_kernel = q_birefnet.decoder.decoder_block1.conv_out.kernel[...]

    # Sensitive input stem, deformable coordinate offsets, and 1-channel output head stay float.
    assert isinstance(patch_kernel, jax.Array)
    assert isinstance(head_kernel, jax.Array)
    deform_blk = q_birefnet.decoder.decoder_block1.dec_att
    assert deform_blk is not None
    offset_kernel = deform_blk.aspp_deforms[0].atrous_conv.offset_conv.kernel[...]  # type: ignore[union-attr]
    deform_reg_kernel = deform_blk.aspp_deforms[0].atrous_conv.regular_conv.kernel[...]  # type: ignore[union-attr]
    assert isinstance(offset_kernel, jax.Array)

    # Body Conv, Linear, and DeformableConv2d.regular_conv weights are boxed WithAux[QArray].
    assert not isinstance(body_kernel, jax.Array)
    assert not isinstance(deform_reg_kernel, jax.Array)
    assert type(body_kernel).__name__ in {"WithAux", "QArray"}
    assert type(deform_reg_kernel).__name__ in {"WithAux", "QArray"}

    # Post-init compressed-QArray models retain fused ASPPDeformable & strip-tiled head execution,
    # matching unfused submodule execution within float32 rounding tolerance.
    assert can_fuse_conv_weights(q_birefnet.decoder.conv_out1)
    assert can_fuse_conv_weights(deform_blk.conv1)  # type: ignore[arg-type]
    probe_hr = jax.random.normal(jax.random.key(31), (1, 64, 64, 3), dtype=jnp.float32)
    fused_pred = np.asarray(q_birefnet(probe_hr, train=False).preds[-1])
    for _, mod in nnx.iter_modules(q_birefnet):
        if isinstance(mod, nnx.Conv):
            mod._birefnet_boxed_fusion = False  # type: ignore[attr-defined]
    unfused_pred = np.asarray(q_birefnet(probe_hr, train=False).preds[-1])
    np.testing.assert_allclose(fused_pred, unfused_pred, atol=1e-5, rtol=1e-5)

    # Folded eval BatchNorm attributes on the quantized clone are cleared to None.
    assert q_birefnet.decoder.decoder_block1.bn_in is None
    assert q_birefnet.decoder.decoder_block1.bn_out is None
    # Original unquantized model retains its BatchNorm layers intact.
    assert birefnet.decoder.decoder_block1.bn_in is not None

    # Excluding all paths in simulated mode leaves outputs bit-for-bit identical.
    small_net = _TinyConvNet(rngs=nnx.Rngs(10))
    sample = jax.random.normal(jax.random.key(10), (1, 16, 16, 3), dtype=jnp.float32)
    q_none = quantize_model(
        small_net,
        QuantRecipe.w8_int8(execution=QuantExecution.SIMULATED, exclude_modules=(".*",)),
        sample,
    )
    np.testing.assert_array_equal(np.asarray(q_none(sample)), np.asarray(small_net(sample)))

    with pytest.raises(ValueError, match="Invalid exclude_modules regex"):
        QuantRecipe(exclude_modules=("[unterminated",))
    with pytest.raises(ValueError, match="group_size"):
        QuantRecipe(group_size=0)


def test_qat_model_supports_value_and_grad() -> None:
    model = _TinyConvNet(rngs=nnx.Rngs(5))
    sample = jax.random.normal(jax.random.key(6), (2, 16, 16, 3), dtype=jnp.float32)
    target = jnp.ones((2, 16, 16, 1), dtype=jnp.float32)

    q_train = qat_model(model, QuantRecipe.w8a8_int8(fold_bn=False), sample)

    def loss_fn(m: _TinyConvNet) -> jax.Array:
        return jnp.mean((m(sample) - target) ** 2)

    loss_val, grads = nnx.value_and_grad(loss_fn)(q_train)
    assert bool(jnp.isfinite(loss_val))
    grad_leaves = jax.tree.leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
    assert any(float(jnp.linalg.norm(g)) > 0.0 for g in grad_leaves)

    # Training-only Stochastic Rounding (INT8 + FP8) varies stochastically during training and
    # reverts to exact deterministic RTN when disabled for evaluation.
    for recipe in (
        QuantRecipe.w8a8_int8(fold_bn=False),
        QuantRecipe.w8a8_fp8(fold_bn=False),
    ):
        q_rtn = qat_model(model, recipe, sample, stochastic_rounding=False)
        q_sr = qat_model(model, recipe, sample, stochastic_rounding=True, seed=17)

        sr_loss, sr_grads = nnx.value_and_grad(loss_fn)(q_sr)
        assert bool(jnp.isfinite(sr_loss))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(sr_grads))

        out_sr_1 = np.asarray(q_sr(sample))
        out_sr_2 = np.asarray(q_sr(sample))
        assert not np.array_equal(out_sr_1, out_sr_2)

        q_sr.set_attributes(birefnet_sr_enabled=False)
        out_eval_1 = np.asarray(q_sr(sample))
        out_eval_2 = np.asarray(q_sr(sample))
        np.testing.assert_array_equal(out_eval_1, out_eval_2)
        np.testing.assert_array_equal(out_eval_1, np.asarray(q_rtn(sample)))


def test_stablehlo_orbax_and_pjrt_bundle_export_roundtrip_including_4bit(tmp_path: Path) -> None:
    fp_model = _make_tiny_birefnet(seed=3)
    model = quantize_model(fp_model, QuantRecipe.birefnet_safe(QuantScheme.W4_NF4, group_size=16))
    sample = jax.random.normal(jax.random.key(9), (1, 64, 64, 3), dtype=jnp.float32)
    expected = np.asarray(model(sample, train=False).preds[-1])

    # 1. Quantized 4-bit StableHLO FlatBuffers save/load roundtrip across cpu/cuda/tpu.
    exported = export_stablehlo(model, height=64, width=64)
    assert set(exported.platforms) == {"cpu", "cuda", "tpu"}

    artifact_path = save_exported(exported, tmp_path / "birefnet_nf4.stablehlo")
    assert artifact_path.is_file()
    reloaded = load_exported(artifact_path)
    actual = np.asarray(reloaded.call(sample))
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)

    # 2. Stateless 4-bit quantized Orbax + StableHLO serving bundle roundtrip & weight swap.
    orbax_dir = tmp_path / "orbax_nf4_bundle"
    orbax_meta = export_orbax_serving_bundle(
        model,
        orbax_dir,
        height=64,
        width=64,
        model_name="tiny_birefnet_nf4",
    )
    assert orbax_meta.platforms == ("cpu", "cuda", "tpu")
    assert orbax_meta.input_shape == (1, 64, 64, 3)
    assert orbax_meta.output_shape == (1, 64, 64, 1)

    loaded_exported, loaded_weights, loaded_orbax_meta = load_orbax_serving_bundle(orbax_dir)
    assert loaded_orbax_meta == orbax_meta
    assert isinstance(loaded_weights, nnx.State)
    actual_orbax = np.asarray(loaded_exported.call(loaded_weights, sample))
    np.testing.assert_allclose(actual_orbax, expected, atol=1e-4, rtol=1e-4)

    # Swap 4-bit quantized weights from a distinct seed without re-exporting StableHLO.
    model2 = quantize_model(
        _make_tiny_birefnet(seed=77),
        QuantRecipe.birefnet_safe(QuantScheme.W4_NF4, group_size=16),
    )
    expected2 = np.asarray(model2(sample, train=False).preds[-1])
    assert float(np.max(np.abs(expected - expected2))) > 1e-3
    swapped_weights = extract_serving_state(model2)
    actual_swapped = np.asarray(loaded_exported.call(swapped_weights, sample))
    np.testing.assert_allclose(actual_swapped, expected2, atol=1e-4, rtol=1e-4)

    parsed_orbax_meta = OrbaxServingMetadata.from_dict(
        json.loads((orbax_dir / "metadata.json").read_text(encoding="utf-8"))
    )
    assert parsed_orbax_meta == orbax_meta

    # 3. Quantized raw PJRT AOT bundle export (const_args == 0, pjrt_ifrt stripped).
    bundle_dir = tmp_path / "pjrt_nf4_bundle"
    meta = export_pjrt_bundle(
        model,
        bundle_dir,
        height=64,
        width=64,
        model_name="tiny_birefnet_nf4",
    )
    assert meta.const_args == 0
    assert meta.stripped_ifrt_header_bytes > 0
    assert meta.jax_version == jax.__version__
    assert meta.jaxlib_version == importlib.metadata.version("jaxlib")

    exec_path = bundle_dir / meta.executable_filename
    meta_path = bundle_dir / "metadata.json"
    pjrt_bytes = exec_path.read_bytes()
    assert len(pjrt_bytes) == meta.executable_bytes > 0
    assert b"pjrt_ifrt" not in pjrt_bytes[:64]
    assert PjrtBundleMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8"))) == meta

    # 4. Portable raw StableHLO VHLO bytecode bundle (for native PJRT_Client_Compile).
    vhlo_dir = tmp_path / "vhlo_nf4_bundle"
    vhlo_meta = export_stablehlo_bundle(
        model,
        vhlo_dir,
        height=64,
        width=64,
        model_name="tiny_birefnet_nf4",
    )
    assert vhlo_meta.platforms == ("cpu", "cuda", "tpu")
    assert vhlo_meta.input_shape == (1, 64, 64, 3)
    assert vhlo_meta.output_shape == (1, 64, 64, 1)
    vhlo_bytes = (vhlo_dir / vhlo_meta.bytecode_filename).read_bytes()
    assert len(vhlo_bytes) == vhlo_meta.bytecode_bytes > 0
    assert vhlo_bytes.startswith(b"ML\xefR")
    assert (
        StablehloBundleMetadata.from_dict(
            json.loads((vhlo_dir / "metadata.json").read_text(encoding="utf-8"))
        )
        == vhlo_meta
    )

    # 5. LiteRT metadata roundtrip and optional converter smoke test when installed.
    sample_litert_meta = LitertBundleMetadata(
        model_name="tiny_birefnet",
        input_shape=(1, 64, 64, 3),
        input_dtype="float32",
        output_shape=(1, 64, 64, 1),
        output_dtype="float32",
        model_bytes=1234,
        jax_version=jax.__version__,
    )
    assert LitertBundleMetadata.from_dict(sample_litert_meta.to_dict()) == sample_litert_meta
    try:
        litert_dir = tmp_path / "litert_bundle"
        litert_meta = export_litert_bundle(
            fp_model,
            litert_dir,
            height=64,
            width=64,
            model_name="tiny_birefnet",
        )
        tflite_bytes = (litert_dir / litert_meta.model_filename).read_bytes()
        assert len(tflite_bytes) == litert_meta.model_bytes > 0
        assert b"TFL3" in tflite_bytes[:16]
    except ImportError:
        pass

    # 6. IREE metadata roundtrip and optional compiler smoke test when installed.
    sample_iree_meta = IreeBundleMetadata(
        model_name="tiny_birefnet",
        target_backend="llvm-cpu",
        input_shape=(1, 64, 64, 3),
        input_dtype="float32",
        output_shape=(1, 64, 64, 1),
        output_dtype="float32",
        vmfb_bytes=2048,
        entry_function="jit_infer.main",
        jax_version=jax.__version__,
    )
    assert IreeBundleMetadata.from_dict(sample_iree_meta.to_dict()) == sample_iree_meta
    try:
        iree_dir = tmp_path / "iree_bundle"
        iree_meta = export_iree_bundle(
            fp_model,
            iree_dir,
            height=64,
            width=64,
            model_name="tiny_birefnet",
        )
        vmfb_bytes = (iree_dir / iree_meta.vmfb_filename).read_bytes()
        assert len(vmfb_bytes) == iree_meta.vmfb_bytes > 0
    except ImportError:
        pass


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

    bench = benchmark_model(model, sample, warmup=2, runs=3)
    assert isinstance(bench, BenchmarkResult)
    assert bench.compile_ms > 0.0
    assert bench.min_ms > 0.0
    assert bench.min_ms <= bench.median_ms <= bench.max_ms
    assert bench.throughput_fps > 0.0
    assert bench.input_shape == (2, 16, 16, 3)

    trace_dir = tmp_path / "xprof_trace"
    with trace_to(trace_dir) as yielded_dir:
        assert yielded_dir == trace_dir.resolve()
        jax.block_until_ready(model(sample))
    assert trace_dir.is_dir()
