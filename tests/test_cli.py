"""End-to-end tests for ``birefnet_jax.cli`` subcommands and argument parsing."""

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from flax import nnx
from PIL import Image

from birefnet_jax import cli
from birefnet_jax.backbones import SwinConfig
from birefnet_jax.models import (
    BackboneName,
    BiRefNet,
    BiRefNetConfig,
    DecoderAttentionType,
    MultiScaleInputMode,
    SqueezeBlockType,
)
from birefnet_jax.quantize import QuantRecipe, load_exported, load_orbax_serving_bundle
from birefnet_jax.types import Precision


@dataclass(frozen=True, slots=True)
class _FakeOptimizerConfig:
    grad_accum_steps: int = 1


@dataclass(frozen=True, slots=True)
class _FakeTrainConfig:
    path: str
    pretrained_weights: str | None = None
    num_steps: int = 100
    optimizer: _FakeOptimizerConfig = _FakeOptimizerConfig()


def _make_tiny_birefnet(precision: Precision = Precision.FLOAT32) -> BiRefNet:
    swin = SwinConfig(
        embed_dim=16,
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
        dec_att=DecoderAttentionType.ASPP,
        squeeze_block=SqueezeBlockType.BASIC_DEC_BLK_X1,
        dec_ipt=False,
        ms_supervision=False,
        out_ref=False,
        precision=precision,
    )
    return BiRefNet(cfg, rngs=nnx.Rngs(0))


def test_parser_subcommands_and_size_validation() -> None:
    parser = cli.build_parser()

    seg_args = parser.parse_args(
        [
            "segment",
            "in.png",
            "-o",
            "out.png",
            "--size",
            "512x256",
            "--quantize",
            "w4_nf4",
            "--group-size",
            "32",
            "--no-refine-foreground",
        ]
    )
    assert seg_args.command == "segment"
    assert seg_args.size == (512, 256)
    assert seg_args.quantize == "w4_nf4"
    assert seg_args.group_size == 32
    assert seg_args.refine_foreground is False

    sq_args = parser.parse_args(["segment", "in.png", "-o", "out.png", "--size", "512"])
    assert sq_args.size == (512, 512)
    assert sq_args.quantize is None

    with pytest.raises(SystemExit):
        parser.parse_args(["segment", "in.png", "-o", "out.png", "--size", "0x512"])

    # export defaults include TPU and accept --format orbax + --quantize
    exp_args = parser.parse_args(
        ["export", "--format", "orbax", "-o", "bundle_dir", "--quantize", "w8_int8"]
    )
    assert exp_args.format == "orbax"
    assert exp_args.platforms == "cpu,cuda,tpu"
    assert exp_args.quantize == "w8_int8"

    # data-free quantize flags (no calibration dataset flags)
    qtz_args = parser.parse_args(
        [
            "quantize",
            "--recipe",
            "w4_nf4",
            "--group-size",
            "64",
            "--exclude-io",
            "--eval-quality",
        ]
    )
    assert qtz_args.recipe == "w4_nf4"
    assert qtz_args.group_size == 64
    assert qtz_args.exclude_io is True
    assert qtz_args.eval_quality is True

    # train override flags
    trn_args = parser.parse_args(
        [
            "train",
            "--config",
            "configs/train.yaml",
            "--pretrained",
            "weights/model.safetensors",
            "--steps",
            "250",
            "--grad-accum-steps",
            "4",
            "--trace-dir",
            "/tmp/xprof",
            "--no-explicit-sharding",
        ]
    )
    assert trn_args.config == "configs/train.yaml"
    assert trn_args.pretrained == "weights/model.safetensors"
    assert trn_args.steps == 250
    assert trn_args.grad_accum_steps == 4
    assert trn_args.trace_dir == "/tmp/xprof"
    assert trn_args.no_explicit_sharding is True

    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--config", "configs/train.yaml", "--steps", "0"])
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--config", "configs/train.yaml", "--grad-accum-steps", "0"])


def test_cli_segment_quantize_export_and_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _fake_load_model(
        model_name: str,
        *,
        weights: str | None,
        precision: Precision,
        quantize: QuantRecipe | None = None,
        eval_mode: bool = False,
    ) -> BiRefNet:
        del model_name, weights, eval_mode
        from birefnet_jax.quantize import quantize_model

        m = _make_tiny_birefnet(precision)
        if quantize is not None:
            return quantize_model(m, quantize, inplace=True)
        return m

    monkeypatch.setattr(cli, "_load_model", _fake_load_model)

    # 1. segment single image with data-free --quantize w4_nf4 -> RGBA cutout
    in_img = tmp_path / "photo.png"
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 256, size=(24, 36, 3), dtype=np.uint8), mode="RGB").save(in_img)

    out_rgba = tmp_path / "cutout.png"
    rc = cli.main(
        [
            "segment",
            str(in_img),
            "-o",
            str(out_rgba),
            "--size",
            "64x64",
            "--precision",
            "float16",
            "--quantize",
            "w4_nf4",
            "--group-size",
            "16",
            "--no-cache",
        ]
    )
    assert rc == 0
    assert out_rgba.is_file()
    with Image.open(out_rgba) as im:
        assert im.mode == "RGBA"
        assert im.size == (36, 24)

    # 2. segment directory -> both mask + RGBA files
    in_dir = tmp_path / "batch_in"
    in_dir.mkdir()
    Image.fromarray(rng.integers(0, 256, size=(20, 28, 3), dtype=np.uint8), mode="RGB").save(
        in_dir / "img1.png"
    )
    Image.fromarray(rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8), mode="RGB").save(
        in_dir / "img2.jpg"
    )
    out_dir = tmp_path / "batch_out"
    rc = cli.main(
        [
            "segment",
            str(in_dir),
            "-o",
            str(out_dir),
            "--size",
            "64",
            "--save-mask",
            "--save-rgba",
            "--no-refine-foreground",
            "--no-cache",
        ]
    )
    assert rc == 0
    assert (out_dir / "img1_mask.png").is_file()
    assert (out_dir / "img1_rgba.png").is_file()
    assert (out_dir / "img2_mask.png").is_file()
    assert (out_dir / "img2_rgba.png").is_file()
    with Image.open(out_dir / "img1_mask.png") as m_im:
        assert m_im.mode == "L"
        assert m_im.size == (28, 20)

    # 3. data-free quantize subcommand with memory compression report, quality eval & benchmark
    capsys.readouterr()
    rc = cli.main(
        [
            "quantize",
            "--recipe",
            "w4_nf4",
            "--group-size",
            "16",
            "--height",
            "64",
            "--width",
            "64",
            "--exclude-io",
            "--eval-quality",
            "--benchmark",
            "--warmup",
            "1",
            "--runs",
            "2",
        ]
    )
    assert rc == 0
    q_stdout = capsys.readouterr().out
    assert "(data-free)" in q_stdout
    assert "exclude_io=True" in q_stdout
    assert "MiB ->" in q_stdout
    assert "MAE=" in q_stdout
    assert "mask_IoU=" in q_stdout

    # 4. export stablehlo, quantized orbax, and pjrt subcommands
    stablehlo_out = tmp_path / "exported.stablehlo"
    rc = cli.main(
        [
            "export",
            "--format",
            "stablehlo",
            "-o",
            str(stablehlo_out),
            "--height",
            "64",
            "--width",
            "64",
        ]
    )
    assert rc == 0
    loaded_shlo = load_exported(stablehlo_out)
    assert "tpu" in loaded_shlo.platforms

    orbax_dir = tmp_path / "exported_orbax"
    rc = cli.main(
        [
            "export",
            "--format",
            "orbax",
            "-o",
            str(orbax_dir),
            "--height",
            "64",
            "--width",
            "64",
            "--quantize",
            "w8_int8",
        ]
    )
    assert rc == 0
    orbax_exp, orbax_weights, orbax_meta = load_orbax_serving_bundle(orbax_dir)
    assert orbax_exp is not None
    assert isinstance(orbax_weights, nnx.State)
    assert orbax_meta.platforms == ("cpu", "cuda", "tpu")

    pjrt_dir = tmp_path / "exported_pjrt"
    rc = cli.main(
        [
            "export",
            "--format",
            "pjrt",
            "-o",
            str(pjrt_dir),
            "--height",
            "64",
            "--width",
            "64",
        ]
    )
    assert rc == 0
    meta = json.loads((pjrt_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["const_args"] == 0
    assert (pjrt_dir / "executable.pjrt").is_file()

    # 5. train subcommand lazy-imports birefnet_jax.training and wires all CLI overrides
    recorded: dict[str, Any] = {}
    fake_training = types.ModuleType("birefnet_jax.training")

    def _fake_load_train_config(path: str) -> _FakeTrainConfig:
        recorded["loaded_path"] = path
        return _FakeTrainConfig(path=path)

    def _fake_create_sharding(*, explicit: bool = True) -> dict[str, bool]:
        recorded["explicit_sharding"] = explicit
        return {"explicit": explicit}

    def _fake_train_birefnet(
        cfg: _FakeTrainConfig,
        *,
        sharding: Any = None,
        trace_dir: str | None = None,
    ) -> dict[str, Any]:
        recorded["cfg"] = cfg
        recorded["sharding"] = sharding
        recorded["trace_dir"] = trace_dir
        return {"status": "ok"}

    fake_training.load_train_config = _fake_load_train_config  # type: ignore[attr-defined]
    fake_training.create_data_parallel_sharding = _fake_create_sharding  # type: ignore[attr-defined]
    fake_training.train_birefnet = _fake_train_birefnet  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "birefnet_jax.training", fake_training)

    rc = cli.main(
        [
            "train",
            "--config",
            "configs/train.yaml",
            "--pretrained",
            "ckpt.safetensors",
            "--steps",
            "42",
            "--grad-accum-steps",
            "4",
            "--trace-dir",
            str(tmp_path / "trace"),
            "--no-explicit-sharding",
        ]
    )
    assert rc == 0
    assert recorded["loaded_path"] == "configs/train.yaml"
    assert recorded["explicit_sharding"] is False
    assert recorded["trace_dir"] == str(tmp_path / "trace")
    assert recorded["cfg"].pretrained_weights == "ckpt.safetensors"
    assert recorded["cfg"].num_steps == 42
    assert recorded["cfg"].optimizer.grad_accum_steps == 4
