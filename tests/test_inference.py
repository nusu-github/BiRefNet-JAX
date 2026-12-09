"""Behavioral tests for ``birefnet_jax.inference`` preprocessing, cutout, and predictor."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from birefnet_jax.backbones import SwinConfig
from birefnet_jax.inference import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    BiRefNetPredictor,
    PredictorConfig,
    apply_alpha_cutout,
    estimate_foreground_blur_fusion,
    load_image_rgb,
    postprocess_mask,
    preprocess_batch,
    preprocess_image,
)
from birefnet_jax.models import (
    BackboneName,
    BiRefNet,
    BiRefNetConfig,
    DecoderAttentionType,
    MultiScaleInputMode,
    SqueezeBlockType,
)
from birefnet_jax.quantize import QuantScheme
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


def test_preprocess_and_postprocess_exact_normalization_and_resizing(tmp_path: Path) -> None:
    rgb = np.zeros((30, 50, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    rgb[:, :, 1] = 128
    rgb[:, :, 2] = 0

    img_path = tmp_path / "sample.png"
    Image.fromarray(rgb, mode="RGB").save(img_path)
    loaded = load_image_rgb(img_path)
    np.testing.assert_array_equal(loaded, rgb)

    x = preprocess_image(loaded, target_size=(32, 32), dtype=jnp.dtype(jnp.float32))
    assert x.shape == (1, 32, 32, 3)
    assert x.dtype == jnp.float32

    expected_pixel = (
        np.array([255.0, 128.0, 0.0], dtype=np.float32) / 255.0
        - np.array(IMAGENET_MEAN, dtype=np.float32)
    ) / np.array(IMAGENET_STD, dtype=np.float32)
    np.testing.assert_allclose(np.asarray(x[0, 16, 16]), expected_pixel, atol=1e-5)

    batch = preprocess_batch([rgb, rgb[:20, :20]], target_size=(32, 32))
    assert batch.shape == (2, 32, 32, 3)

    # Postprocess logits -> sigmoid -> resize back to original non-square (30, 50).
    logits = jnp.zeros((1, 16, 16, 1), dtype=jnp.float32)
    mask_f32 = postprocess_mask(logits, orig_hw=(30, 50), as_uint8=False)
    assert mask_f32.shape == (30, 50)
    assert mask_f32.dtype == np.float32
    np.testing.assert_allclose(mask_f32, 0.5, atol=1e-6)

    mask_u8 = postprocess_mask(logits + 20.0, orig_hw=(30, 50), as_uint8=True)
    assert mask_u8.shape == (30, 50)
    assert mask_u8.dtype == np.uint8
    np.testing.assert_array_equal(mask_u8, 255)


def test_blur_fusion_reduces_background_color_bleed_on_soft_alpha() -> None:
    height, width = 64, 64
    true_fg = np.broadcast_to(np.array([0.85, 0.10, 0.10], dtype=np.float32), (height, width, 3))
    true_bg = np.broadcast_to(np.array([0.05, 0.15, 0.90], dtype=np.float32), (height, width, 3))

    # Smooth horizontal alpha transition across the middle.
    x_ramp = np.clip((np.arange(width, dtype=np.float32) - 24.0) / 16.0, 0.0, 1.0)
    alpha = np.broadcast_to(x_ramp[None, :], (height, width)).copy()

    composited = alpha[:, :, None] * true_fg + (1.0 - alpha[:, :, None]) * true_bg
    composited_u8 = np.rint(composited * 255.0).astype(np.uint8)

    est_fg = estimate_foreground_blur_fusion(composited, alpha, radius=31, fine_radius=5)
    assert est_fg.shape == (height, width, 3)
    assert est_fg.dtype == np.float32
    assert float(est_fg.min()) >= 0.0
    assert float(est_fg.max()) <= 1.0

    # In the semi-transparent boundary region, blur fusion must strongly suppress blue BG spill.
    transition = (alpha >= 0.2) & (alpha <= 0.8)
    raw_err = float(np.mean(np.abs(composited[transition] - true_fg[transition])))
    refined_err = float(np.mean(np.abs(est_fg[transition] - true_fg[transition])))
    assert refined_err < raw_err * 0.5

    # RGBA cutout returns uint8 (H, W, 4) and handles resized alpha cleanly.
    rgba = apply_alpha_cutout(composited_u8, alpha[::2, ::2], refine_foreground=True, radius=21)
    assert rgba.shape == (height, width, 4)
    assert rgba.dtype == np.uint8
    assert int(rgba[32, 0, 3]) == 0
    assert int(rgba[32, -1, 3]) == 255


def test_birefnet_predictor_single_rgba_and_varying_size_batch(tmp_path: Path) -> None:
    model = _make_tiny_birefnet()
    cfg = PredictorConfig(
        input_size=(32, 32),
        precision=Precision.FLOAT32,
        refine_foreground=True,
        foreground_radius=11,
        enable_cache=False,
    )
    predictor = BiRefNetPredictor(model, config=cfg)

    rng = np.random.default_rng(7)
    img_a = rng.integers(0, 256, size=(40, 56, 3), dtype=np.uint8)
    img_b = rng.integers(0, 256, size=(28, 36, 3), dtype=np.uint8)
    img_a_path = tmp_path / "a.png"
    Image.fromarray(img_a, mode="RGB").save(img_a_path)

    mask_arr = predictor.predict_mask(img_a)
    mask_path = predictor.predict_mask(img_a_path)
    assert mask_arr.shape == (40, 56)
    assert mask_arr.dtype == np.float32
    assert float(mask_arr.min()) >= 0.0
    assert float(mask_arr.max()) <= 1.0
    np.testing.assert_allclose(mask_arr, mask_path, atol=1e-6)

    rgba = predictor.predict_rgba(img_a)
    assert rgba.shape == (40, 56, 4)
    assert rgba.dtype == np.uint8

    batch_masks = predictor.predict_batch([img_a, img_b])
    assert len(batch_masks) == 2
    assert batch_masks[0].shape == (40, 56)
    assert batch_masks[1].shape == (28, 36)
    np.testing.assert_allclose(batch_masks[0], mask_arr, atol=1e-5)

    with pytest.raises(ValueError, match="Unknown pretrained model"):
        BiRefNetPredictor.from_pretrained("NonExistentModel")

    # Data-free quantized predictor (W4_NF4 in FP16) produces valid bounded masks matching FP shape.
    q_cfg = PredictorConfig(
        input_size=(64, 64),
        precision=Precision.FLOAT16,
        quantize=QuantScheme.W4_NF4,
        refine_foreground=False,
        enable_cache=False,
    )
    q_pred = BiRefNetPredictor(_make_tiny_birefnet(Precision.FLOAT16), config=q_cfg)
    q_mask = q_pred.predict_mask(img_a)
    assert q_mask.shape == (40, 56)
    assert q_mask.dtype == np.float32
    assert bool(np.all(np.isfinite(q_mask)))
    assert 0.0 <= float(q_mask.min()) <= float(q_mask.max()) <= 1.0

    with pytest.raises(ValueError, match="not a valid QuantScheme"):
        PredictorConfig(quantize="invalid_scheme")
