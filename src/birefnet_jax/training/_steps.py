"""Donated JIT training step and evaluation routines for BiRefNet-JAX."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from birefnet_jax.losses import (
    PixLossConfig,
    SegmentationMetrics,
    compute_birefnet_loss,
    evaluate_mask_pair,
)
from birefnet_jax.training._ema import ema_model, update_ema_state

if TYPE_CHECKING:
    from collections.abc import Iterable

    from birefnet_jax.models import BiRefNet
    from birefnet_jax.training._sharding import DataParallelMesh

_DEFAULT_LOSS_CONFIG = PixLossConfig.dis5k()


class TrainStepMetrics(NamedTuple):
    """Scalar metrics produced by a single :func:`birefnet_train_step` invocation.

    Attributes:
        total_loss: Combined pixel, GDT, and optional classification scalar loss.
        loss_pix: Summed multi-scale pixel loss across decoder heads.
        loss_gdt: Gradient-guided decoder training (GDT) BCE loss (``0.0`` if disabled).
        grad_norm: Global L2 norm of parameter gradients prior to clipping.
        ema_decay: EMA decay applied during this step.
    """

    total_loss: jax.Array
    loss_pix: jax.Array
    loss_gdt: jax.Array
    grad_norm: jax.Array
    ema_decay: jax.Array


@nnx.jit(
    donate_argnames=("model", "optimizer", "ema_state"),
    static_argnames=("loss_config",),
)
def birefnet_train_step(
    model: BiRefNet,
    optimizer: nnx.Optimizer[BiRefNet],
    ema_state: nnx.State | None,
    images: jax.Array,
    masks: jax.Array,
    *,
    loss_config: PixLossConfig = _DEFAULT_LOSS_CONFIG,
    ema_decay: float | jax.Array = 0.999,
    cls_targets: jax.Array | None = None,
) -> tuple[TrainStepMetrics, nnx.State | None]:
    """Execute one donated, JIT-compiled BiRefNet training step.

    Buffer-donates ``model``, ``optimizer``, and ``ema_state`` so XLA aliases their
    updated outputs in-place without duplicating parameter memory.

    Args:
        model: Live :class:`BiRefNet` module updated in-place.
        optimizer: Flax ``nnx.Optimizer`` updated in-place.
        ema_state: Optional shadow EMA ``nnx.State`` (donated; use the returned state).
        images: Input RGB batch in NHWC ``(B, H, W, 3)``.
        masks: Target mask batch in NHWC ``(B, H, W, 1)`` with values in ``[0, 1]``.
        loss_config: Static frozen :class:`PixLossConfig` loss weights.
        ema_decay: Scalar EMA decay rate for this step.
        cls_targets: Optional integer class labels ``(B,)`` for auxiliary classification.

    Returns:
        Tuple ``(metrics, next_ema_state)``.
    """

    def _loss_fn(mod: BiRefNet) -> tuple[jax.Array, dict[str, jax.Array]]:
        out = mod(images, train=True)
        cls_logits = (out.class_logits,) if out.class_logits is not None else ()
        return compute_birefnet_loss(
            out.preds,
            masks,
            gdt_preds=out.gdt_preds,
            gdt_labels=out.gdt_labels,
            cls_logits=cls_logits,
            cls_targets=cls_targets,
            config=loss_config,
        )

    (total_loss, breakdown), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(model)
    grad_norm = optax.tree.norm(grads)
    optimizer.update(model, grads)

    decay_arr = jnp.asarray(ema_decay, dtype=jnp.float32)
    next_ema = (
        update_ema_state(ema_state, model, decay=decay_arr) if ema_state is not None else None
    )

    metrics = TrainStepMetrics(
        total_loss=total_loss,
        loss_pix=breakdown.get("loss_pix", total_loss),
        loss_gdt=breakdown.get("loss_gdt", jnp.array(0.0, dtype=jnp.float32)),
        grad_norm=grad_norm,
        ema_decay=decay_arr,
    )
    return metrics, next_ema


@nnx.jit
def evaluate_birefnet_step(model: BiRefNet, images: jax.Array) -> jax.Array:
    """Run deterministic eval forward pass and return foreground probabilities ``(B, H, W, 1)``."""
    out = model(images, train=False)
    return jax.nn.sigmoid(out.preds[-1].astype(jnp.float32))


def evaluate_birefnet(
    model: BiRefNet,
    eval_batches: Iterable[dict[str, Any]],
    *,
    max_batches: int | None = None,
    use_ema_state: nnx.State | None = None,
    sharding: DataParallelMesh | None = None,
) -> SegmentationMetrics:
    """Evaluate a :class:`BiRefNet` model across validation batches using DIS/matting metrics.

    Args:
        model: :class:`BiRefNet` instance to evaluate (never mutated).
        eval_batches: Iterable yielding ``{"image": (B,H,W,3), "mask": (B,H,W,1)}`` dicts.
        max_batches: Optional cap on number of batches evaluated.
        use_ema_state: Optional shadow EMA state to evaluate instead of live weights.
        sharding: Optional :class:`DataParallelMesh` used to shard evaluation batches.

    Returns:
        Dataset-averaged :class:`SegmentationMetrics` (MAE, S-measure, F-measure,
        E-measure, and IoU).

    Raises:
        ValueError: If ``eval_batches`` yields zero samples.
    """
    eval_mod = ema_model(model, use_ema_state) if use_ema_state is not None else model
    per_sample: list[SegmentationMetrics] = []

    for batch_idx, raw_batch in enumerate(eval_batches):
        if max_batches is not None and batch_idx >= max_batches:
            break
        if sharding is not None:
            batch = sharding.shard_batch(raw_batch)
            images = batch["image"]
        else:
            images = jnp.asarray(raw_batch["image"])
        probs = np.asarray(evaluate_birefnet_step(eval_mod, images))
        gt_masks = np.asarray(raw_batch["mask"])

        per_sample.extend(evaluate_mask_pair(probs[i], gt_masks[i]) for i in range(probs.shape[0]))

    if not per_sample:
        msg = "eval_batches yielded zero samples."
        raise ValueError(msg)

    n = float(len(per_sample))
    return SegmentationMetrics(
        mae=sum(m.mae for m in per_sample) / n,
        s_measure=sum(m.s_measure for m in per_sample) / n,
        max_f=sum(m.max_f for m in per_sample) / n,
        mean_f=sum(m.mean_f for m in per_sample) / n,
        adaptive_f=sum(m.adaptive_f for m in per_sample) / n,
        weighted_f=sum(m.weighted_f for m in per_sample) / n,
        max_e=sum(m.max_e for m in per_sample) / n,
        mean_e=sum(m.mean_e for m in per_sample) / n,
        adaptive_e=sum(m.adaptive_e for m in per_sample) / n,
        iou=sum(m.iou for m in per_sample) / n,
    )
