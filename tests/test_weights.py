"""Tests for safetensors I/O, restricted PyTorch ZIP loader, weight conversion, and Hub download."""

from __future__ import annotations

import functools
import http.server
import io
import os
import pickle
import socketserver
import threading
import zipfile
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
import pytest
from flax import nnx
from safetensors.numpy import save_file as save_np_safetensors

if TYPE_CHECKING:
    from pathlib import Path

from birefnet_jax.backbones import PVTv2Config, SwinConfig
from birefnet_jax.models import (
    BackboneName,
    BiRefNet,
    BiRefNetConfig,
    DecoderAttentionType,
)
from birefnet_jax.weights import (
    PRETRAINED_MODELS,
    download_weights,
    load_birefnet_weights,
    load_nnx_safetensors,
    load_pytorch_state_dict,
    load_safetensors_state_dict,
    save_nnx_safetensors,
)
from birefnet_jax.weights._pytorch_io import flatten_nnx_state_dict


def _tiny_swin_birefnet(seed: int = 0) -> BiRefNet:
    cfg = BiRefNetConfig(
        backbone=BackboneName.SWIN_V1_T,
        backbone_config=SwinConfig(
            embed_dim=16,
            depths=(2, 2, 2, 2),
            num_heads=(2, 2, 4, 8),
            window_size=4,
            mlp_ratio=2.0,
            drop_path_rate=0.0,
        ),
        dec_att=DecoderAttentionType.ASPP_DEFORMABLE,
    )
    return BiRefNet(cfg, rngs=nnx.Rngs(seed))


def _tiny_pvt_birefnet(seed: int = 0) -> BiRefNet:
    cfg = BiRefNetConfig(
        backbone=BackboneName.PVT_V2_B0,
        backbone_config=PVTv2Config(
            embed_dims=(16, 32, 64, 128),
            num_heads=(1, 2, 4, 8),
            mlp_ratios=(2.0, 2.0, 2.0, 2.0),
            depths=(1, 1, 1, 1),
            sr_ratios=(2, 2, 1, 1),
            drop_path_rate=0.0,
        ),
        dec_att=DecoderAttentionType.ASPP,
    )
    return BiRefNet(cfg, rngs=nnx.Rngs(seed))


def _nnx_to_synthetic_pytorch_state_dict(
    model: BiRefNet,
    *,
    is_pvt: bool = False,
    add_prefix: str = "",
    cast_fp16: bool = False,
) -> dict[str, np.ndarray]:
    """Invert our NNX state dict into an exact upstream PyTorch / HuggingFace state dict."""
    flat = flatten_nnx_state_dict(model)
    pt: dict[str, np.ndarray] = {}

    for nnx_key, var in flat.items():
        arr = np.asarray(var[...])
        key = nnx_key

        # Reverse structural rewrites
        if is_pvt:
            for stage in range(4):
                key = key.replace(f"bb.patch_embeds.{stage}.", f"bb.patch_embed{stage + 1}.")
                key = key.replace(f"bb.blocks.{stage}.", f"bb.block{stage + 1}.")
                key = key.replace(f"bb.norms.{stage}.", f"bb.norm{stage + 1}.")
        else:
            for stage in range(4):
                key = key.replace(f"bb.norms.{stage}.", f"bb.norm{stage}.")

        key = key.replace("decoder.conv_out1.", "decoder.conv_out1.0.")
        for k in (2, 3, 4):
            key = key.replace(f"decoder.gdt_convs_{k}.conv.", f"decoder.gdt_convs_{k}.0.")
            key = key.replace(f"decoder.gdt_convs_{k}.bn.", f"decoder.gdt_convs_{k}.1.")
            key = key.replace(f"decoder.gdt_convs_pred_{k}.", f"decoder.gdt_convs_pred_{k}.0.")
            key = key.replace(f"decoder.gdt_convs_attn_{k}.", f"decoder.gdt_convs_attn_{k}.0.")
        key = key.replace(".global_avg_pool.conv.", ".global_avg_pool.1.")
        key = key.replace(".global_avg_pool.bn.", ".global_avg_pool.2.")

        prefix, leaf = key.rsplit(".", 1)
        if leaf == "kernel":
            pt_key = f"{prefix}.weight"
            if arr.ndim == 4:
                arr = np.transpose(arr, (3, 2, 0, 1))  # HWIO -> OIHW
            elif arr.ndim == 2:
                arr = np.transpose(arr, (1, 0))  # IO -> OI
        elif leaf == "scale":
            pt_key = f"{prefix}.weight"
        elif leaf == "mean":
            pt_key = f"{prefix}.running_mean"
            # Also inject PyTorch-only num_batches_tracked buffer to test skipping.
            pt[f"{add_prefix}{prefix}.num_batches_tracked"] = np.array(42, dtype=np.int64)
        elif leaf == "var":
            pt_key = f"{prefix}.running_var"
        else:
            pt_key = key
            if leaf == "relative_position_bias_table":
                pt[f"{add_prefix}{prefix}.relative_position_index"] = np.zeros(
                    (16, 16), dtype=np.int64
                )

        if cast_fp16 and np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float16)
        pt[f"{add_prefix}{pt_key}"] = np.ascontiguousarray(arr)

    return pt


def _write_synthetic_pytorch_zip(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    """Write a PyTorch-compatible ZIP checkpoint (data.pkl + data/<id>) without importing torch."""
    storage_entries: list[tuple[str, bytes]] = []

    # Emit pickle protocol 2 referencing torch._utils._rebuild_tensor_v2 + torch.<Storage>.
    stream = io.BytesIO()
    stream.write(b"\x80\x02")  # PROTO 2
    stream.write(b"ccollections\nOrderedDict\n)R(")  # OrderedDict() + MARK for setitems

    for idx, (name, (arr, storage_name)) in enumerate(tensors.items()):
        key_id = str(idx)
        raw_bytes = np.ascontiguousarray(arr).tobytes()
        storage_entries.append((key_id, raw_bytes))
        numel = arr.size
        shape = arr.shape
        strides = tuple(s // arr.itemsize for s in arr.strides)

        key_pkl = pickle.dumps(name, protocol=2)[2:-1]  # strip PROTO + STOP
        stream.write(key_pkl)

        # _rebuild_tensor_v2(BINPERSID(...), 0, shape, strides, False, OrderedDict())
        stream.write(b"ctorch._utils\n_rebuild_tensor_v2\n(")
        stream.write(b"(")
        stream.write(pickle.dumps("storage", protocol=2)[2:-1])
        stream.write(f"ctorch\n{storage_name}\n".encode("ascii"))
        stream.write(pickle.dumps(key_id, protocol=2)[2:-1])
        stream.write(pickle.dumps("cpu", protocol=2)[2:-1])
        stream.write(pickle.dumps(numel, protocol=2)[2:-1])
        stream.write(b"tQ")  # TUPLE + BINPERSID
        stream.write(pickle.dumps(0, protocol=2)[2:-1])
        stream.write(pickle.dumps(shape, protocol=2)[2:-1])
        stream.write(pickle.dumps(strides, protocol=2)[2:-1])
        stream.write(b"\x89")  # NEWFALSE
        stream.write(b"ccollections\nOrderedDict\n)R")
        stream.write(b"tR")  # TUPLE + REDUCE

    stream.write(b"u.")  # SETITEMS + STOP

    with zipfile.ZipFile(path, mode="w") as zf:
        zf.writestr("archive/data.pkl", stream.getvalue())
        for key_id, raw_bytes in storage_entries:
            zf.writestr(f"archive/data/{key_id}", raw_bytes)


def test_nnx_safetensors_roundtrip_and_strict_checks(tmp_path: Path) -> None:
    src = _tiny_swin_birefnet(seed=1)
    dst = _tiny_swin_birefnet(seed=99)
    x = jax.random.normal(jax.random.key(0), (1, 64, 64, 3))

    # Different seeds produce different outputs before loading.
    assert not np.allclose(
        np.asarray(src(x, train=False).preds[0]), np.asarray(dst(x, train=False).preds[0])
    )

    ckpt_path = save_nnx_safetensors(
        src, tmp_path / "model_nnx.safetensors", metadata={"format": "nnx"}
    )
    assert ckpt_path.is_file()

    missing, unexpected = load_nnx_safetensors(dst, ckpt_path, strict=True)
    assert missing == []
    assert unexpected == []
    np.testing.assert_allclose(
        np.asarray(dst(x, train=False).preds[0]),
        np.asarray(src(x, train=False).preds[0]),
        atol=1e-6,
    )

    # Verify strict error on unexpected key in safetensors file.
    raw = load_safetensors_state_dict(ckpt_path)
    raw["bogus.extra.key"] = np.zeros((1,), dtype=np.float32)
    bad_path = tmp_path / "extra.safetensors"
    save_np_safetensors(raw, str(bad_path))
    with pytest.raises(ValueError, match="unexpected"):
        load_nnx_safetensors(dst, bad_path, strict=True)


@pytest.mark.parametrize("is_pvt", [False, True])
def test_load_birefnet_weights_roundtrip_and_prefix_stripping(is_pvt: bool) -> None:
    src = _tiny_pvt_birefnet(seed=2) if is_pvt else _tiny_swin_birefnet(seed=2)
    dst = _tiny_pvt_birefnet(seed=55) if is_pvt else _tiny_swin_birefnet(seed=55)

    # Also test DDP + torch.compile prefix stripping and FP16 -> FP32 casting.
    pt_state = _nnx_to_synthetic_pytorch_state_dict(
        src, is_pvt=is_pvt, add_prefix="module._orig_mod.", cast_fp16=not is_pvt
    )
    report = load_birefnet_weights(dst, pt_state, strict=True)
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()
    assert report.loaded_count == len(flatten_nnx_state_dict(dst))
    assert len(report.skipped_keys) > 0

    x = jax.random.normal(jax.random.key(6), (1, 64, 64, 3))
    y_src = np.asarray(src(x, train=False).preds[0])
    y_dst = np.asarray(dst(x, train=False).preds[0])
    tol = 2e-2 if not is_pvt else 1e-5  # Swin test casts weights through FP16
    np.testing.assert_allclose(y_dst, y_src, rtol=tol, atol=tol)


def test_load_birefnet_weights_strict_error_modes() -> None:
    model = _tiny_swin_birefnet(seed=3)
    pt_state = _nnx_to_synthetic_pytorch_state_dict(model, is_pvt=False)

    # Shape mismatch must fail even when strict=False.
    bad_shape = dict(pt_state)
    bad_shape["decoder.conv_out1.0.bias"] = np.zeros((7,), dtype=np.float32)
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_birefnet_weights(model, bad_shape, strict=False)

    # Missing key must fail under strict=True and report under strict=False.
    missing_state = dict(pt_state)
    del missing_state["decoder.conv_out1.0.bias"]
    with pytest.raises(ValueError, match="missing"):
        load_birefnet_weights(model, missing_state, strict=True)
    report = load_birefnet_weights(model, missing_state, strict=False)
    assert "decoder.conv_out1.bias" in report.missing_keys

    # Unexpected key must fail under strict=True.
    extra_state = dict(pt_state)
    extra_state["unknown.layer.weight"] = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="unexpected"):
        load_birefnet_weights(model, extra_state, strict=True)


def test_restricted_pytorch_zip_loader_and_security_rejection(tmp_path: Path) -> None:
    w_f32 = np.arange(12, dtype=np.float32).reshape(3, 4)
    w_f16 = np.array([-1.5, 0.25, 2.0, 4.5], dtype=np.float16).reshape(2, 2)
    # Encode bfloat16 bit-patterns for [1.0, -2.0, 0.5, 3.0]
    bf16_src = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
    bf16_u16 = (bf16_src.view(np.uint32) >> np.uint32(16)).astype(np.uint16).reshape(2, 2)
    idx_i64 = np.array([1, 2, 3], dtype=np.int64)

    ckpt_path = tmp_path / "model.pth"
    _write_synthetic_pytorch_zip(
        ckpt_path,
        {
            "conv.weight": (w_f32, "FloatStorage"),
            "half.weight": (w_f16, "HalfStorage"),
            "bf.weight": (bf16_u16, "BFloat16Storage"),
            "bn.num_batches_tracked": (idx_i64, "LongStorage"),
        },
    )

    loaded = load_pytorch_state_dict(ckpt_path)
    np.testing.assert_array_equal(loaded["conv.weight"], w_f32)
    np.testing.assert_array_equal(loaded["half.weight"], w_f16)
    np.testing.assert_allclose(loaded["bf.weight"], bf16_src.reshape(2, 2), atol=1e-6)
    np.testing.assert_array_equal(loaded["bn.num_batches_tracked"], idx_i64)

    # Security check: malicious pickle calling os.system must be rejected.
    evil_path = tmp_path / "evil.pth"

    class _Exploit:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (os.system, ("echo pwned",))

    with zipfile.ZipFile(evil_path, mode="w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"x": _Exploit()}, protocol=2))

    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        load_pytorch_state_dict(evil_path)


def test_pretrained_registry_and_atomic_download_weights(tmp_path: Path) -> None:
    expected_models = {
        "BiRefNet",
        "BiRefNet_lite",
        "BiRefNet_lite-2K",
        "BiRefNet-matting",
        "BiRefNet-portrait",
        "BiRefNet_HR",
        "BiRefNet-DIS5K",
    }
    assert expected_models.issubset(PRETRAINED_MODELS.keys())

    # Serve a local safetensors file over HTTP to test atomic download + cache hit.
    serve_root = tmp_path / "server"
    file_dir = serve_root / "ZhengPeng7" / "BiRefNet_lite" / "resolve" / "main"
    file_dir.mkdir(parents=True)
    payload_path = file_dir / "model.safetensors"
    save_np_safetensors({"probe": np.array([1.0, 2.0, 3.0], dtype=np.float32)}, str(payload_path))

    class _SilentHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

    silent = functools.partial(_SilentHandler, directory=str(serve_root))

    with socketserver.TCPServer(("127.0.0.1", 0), silent) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            cache_dir = tmp_path / "cache"
            downloaded = download_weights(
                "BiRefNet_lite",
                cache_dir=cache_dir,
                base_url=f"http://127.0.0.1:{port}",
            )
            assert downloaded.is_file()
            tensors = load_safetensors_state_dict(downloaded)
            np.testing.assert_array_equal(
                tensors["probe"], np.array([1.0, 2.0, 3.0], dtype=np.float32)
            )
            # No leftover temp files in cache directory.
            assert not any(p.name.startswith(".download_") for p in downloaded.parent.iterdir())
        finally:
            httpd.shutdown()
            thread.join(timeout=5.0)

    # Cached hit works even with server shut down.
    cached = download_weights(
        "BiRefNet_lite", cache_dir=tmp_path / "cache", base_url="http://127.0.0.1:1"
    )
    assert cached == downloaded

    with pytest.raises(ValueError, match="Unknown model name"):
        download_weights("nonexistent_model_name", cache_dir=tmp_path / "cache")
