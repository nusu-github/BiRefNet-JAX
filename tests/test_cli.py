"""End-to-end tests for ``birefnet_jax.cli`` subcommands and argument parsing."""

import json
import sys
import types
from pathlib import Path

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
from birefnet_jax.quantize import load_exported
from birefnet_jax.types import Precision


def _make_tiny_birefnet(precision: Precision = Precision.FLOAT32) -> BiRefNet:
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
        precision=precision,
    )
    return BiRefNet(cfg, rngs=nnx.Rngs(0))


def test_parser_subcommands_and_size_validation() -> None:
    parser = cli.build_parser()

    seg_args = parser.parse_args(
        ["segment", "in.png", "-o", "out.png", "--size", "512x256", "--no-refine-foreground"]
    )
    assert seg_args.command == "segment"
    assert seg_args.size == (512, 256)
    assert seg_args.refine_foreground is False

    sq_args = parser.parse_args(["segment", "in.png", "-o", "out.png", "--size", "512"])
    assert sq_args.size == (512, 512)

    with pytest.raises(SystemExit):
        parser.parse_args(["segment", "in.png", "-o", "out.png", "--size", "0x512"])


def test_cli_segment_quantize_export_and_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny_model = _make_tiny_birefnet()

    def _fake_load_model(
        model_name: str,
        *,
        weights: str | None,
        precision: Precision,
    ) -> BiRefNet:
        del model_name, weights, precision
        return tiny_model

    monkeypatch.setattr(cli, "_load_model", _fake_load_model)

    # 1. segment single image -> RGBA cutout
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
            "32x32",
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
            "32",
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

    # 3. quantize subcommand with benchmark
    rc = cli.main(
        [
            "quantize",
            "--recipe",
            "w8a8_fp8",
            "--height",
            "32",
            "--width",
            "32",
            "--benchmark",
            "--warmup",
            "1",
            "--runs",
            "2",
        ]
    )
    assert rc == 0

    # 4. export stablehlo & pjrt subcommands
    stablehlo_out = tmp_path / "exported.stablehlo"
    rc = cli.main(
        [
            "export",
            "--format",
            "stablehlo",
            "-o",
            str(stablehlo_out),
            "--height",
            "32",
            "--width",
            "32",
        ]
    )
    assert rc == 0
    assert load_exported(stablehlo_out) is not None

    pjrt_dir = tmp_path / "exported_pjrt"
    rc = cli.main(
        [
            "export",
            "--format",
            "pjrt",
            "-o",
            str(pjrt_dir),
            "--height",
            "32",
            "--width",
            "32",
        ]
    )
    assert rc == 0
    meta = json.loads((pjrt_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["const_args"] == 0
    assert (pjrt_dir / "executable.pjrt").is_file()

    # 5. train subcommand lazy-imports birefnet_jax.training cleanly
    called: list[str] = []
    fake_training = types.ModuleType("birefnet_jax.training")

    def _fake_load_train_config(path: str) -> dict[str, str]:
        called.append(f"load:{path}")
        return {"path": path}

    def _fake_train_birefnet(cfg: dict[str, str]) -> dict[str, str]:
        called.append(f"train:{cfg['path']}")
        return {"status": "ok"}

    fake_training.load_train_config = _fake_load_train_config  # type: ignore[attr-defined]
    fake_training.train_birefnet = _fake_train_birefnet  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "birefnet_jax.training", fake_training)

    rc = cli.main(["train", "--config", "configs/train.yaml"])
    assert rc == 0
    assert called == ["load:configs/train.yaml", "train:configs/train.yaml"]
