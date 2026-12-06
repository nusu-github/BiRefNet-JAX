"""Numerical parity tests for SwinTransformer and PVTv2 backbones vs upstream PyTorch."""

from __future__ import annotations

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from birefnet_jax.backbones import (
    PVTv2,
    SwinConfig,
    SwinTransformer,
    pvt_v2_b0,
    pvt_v2_b2,
    swin_v1_t,
)

torch = pytest.importorskip("torch")

from tests.parity._torch_refs import (  # noqa: E402
    import_upstream,
    load_torch_backbone_into_nnx,
    max_abs_diff,
    nchw_to_nhwc,
    nhwc_to_nchw,
)

pytestmark = pytest.mark.parity


def _run_backbone_parity(
    pt_model: torch.nn.Module,
    jax_model: nnx.Module,
    hw_list: list[tuple[int, int]],
    *,
    atol: float = 1e-4,
    seed: int = 42,
) -> list[float]:
    """Compare all 4 multi-scale outputs between upstream PyTorch and JAX backbones."""
    pt_model.eval()
    load_torch_backbone_into_nnx(pt_model, jax_model)

    rng = np.random.default_rng(seed)
    worst_diffs: list[float] = []

    @nnx.jit
    def jax_forward(model: nnx.Module, x: jax.Array) -> tuple[jax.Array, ...]:
        return model(x, train=False)

    for h, w in hw_list:
        x_nhwc = rng.standard_normal((1, h, w, 3), dtype=np.float32)
        x_nchw = nhwc_to_nchw(x_nhwc)

        with torch.no_grad():
            pt_outs = pt_model(torch.from_numpy(x_nchw))

        jax_outs = jax_forward(jax_model, jnp.asarray(x_nhwc))
        assert len(jax_outs) == len(pt_outs) == 4

        stage_max = 0.0
        for stage_idx, (pt_feat, jax_feat) in enumerate(zip(pt_outs, jax_outs, strict=True)):
            pt_nhwc = nchw_to_nhwc(pt_feat.detach().cpu().numpy())
            jax_np = np.asarray(jax_feat, dtype=np.float32)
            assert jax_np.shape == pt_nhwc.shape, (
                f"Stage {stage_idx} shape mismatch for {(h, w)}: "
                f"JAX {jax_np.shape} vs PyTorch {pt_nhwc.shape}"
            )
            diff = max_abs_diff(jax_np, pt_nhwc)
            stage_max = max(stage_max, diff)
            np.testing.assert_allclose(
                jax_np,
                pt_nhwc,
                rtol=1e-4,
                atol=atol,
                err_msg=f"Stage {stage_idx} parity failed at {(h, w)} (max_abs={diff:.3e})",
            )
        worst_diffs.append(stage_max)
        print(f"[parity] {type(jax_model).__name__} {h}x{w}: max_abs_diff={stage_max:.3e}")

    jax.clear_caches()
    gc.collect()
    return worst_diffs


def test_swin_v1_t_parity_standard_and_non_window_multiple() -> None:
    """Verify full ``swin_v1_t`` parity on both standard (224x224) and non-window-multiple sizes."""
    torch.manual_seed(0)
    swin_mod = import_upstream("models.backbones.swin_v1")
    pt_bb = swin_mod.swin_v1_t()
    jax_bb = SwinTransformer(swin_v1_t(), rngs=nnx.Rngs(0))

    # 224x224 is a multiple of 4*7=28; 100x84 exercises dynamic window & PatchMerging padding.
    _run_backbone_parity(pt_bb, jax_bb, [(224, 224), (100, 84)], atol=1e-4, seed=11)


def test_swin_window12_parity() -> None:
    """Verify ``swin_v1_l``-style ``window_size=12`` parity on aligned and unaligned sizes."""
    torch.manual_seed(1)
    swin_mod = import_upstream("models.backbones.swin_v1")
    pt_bb = swin_mod.SwinTransformer(
        embed_dim=48,
        depths=[2, 2, 2, 2],
        num_heads=[3, 6, 12, 24],
        window_size=12,
    )
    jax_cfg = SwinConfig(
        embed_dim=48,
        depths=(2, 2, 2, 2),
        num_heads=(3, 6, 12, 24),
        window_size=12,
    )
    jax_bb = SwinTransformer(jax_cfg, rngs=nnx.Rngs(1))

    # 192x192 is 4*48 (4 windows/dim at stage 0); 160x144 forces dynamic padding at multiple stages.
    _run_backbone_parity(pt_bb, jax_bb, [(192, 192), (160, 144)], atol=1e-4, seed=12)


def test_pvt_v2_b0_parity() -> None:
    """Verify full ``pvt_v2_b0`` parity on square and non-square inputs."""
    torch.manual_seed(2)
    pvt_mod = import_upstream("models.backbones.pvt_v2")
    pt_bb = pvt_mod.pvt_v2_b0()
    jax_bb = PVTv2(pvt_v2_b0(), rngs=nnx.Rngs(2))

    _run_backbone_parity(pt_bb, jax_bb, [(128, 128), (160, 128)], atol=1e-4, seed=13)


def test_pvt_v2_b2_parity() -> None:
    """Verify full ``pvt_v2_b2`` parity across all 4 pyramid stages."""
    torch.manual_seed(3)
    pvt_mod = import_upstream("models.backbones.pvt_v2")
    pt_bb = pvt_mod.pvt_v2_b2()
    jax_bb = PVTv2(pvt_v2_b2(), rngs=nnx.Rngs(3))

    _run_backbone_parity(pt_bb, jax_bb, [(128, 128)], atol=1e-4, seed=14)
