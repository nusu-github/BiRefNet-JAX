"""Donated JIT training step and evaluation routines for BiRefNet-JAX."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

from birefnet_jax.losses import (
    PixLossConfig,
    SegmentationMetrics,
    compute_birefnet_loss,
    evaluate_mask_pair,
)
from birefnet_jax.training._ema import ema_model, update_ema_state

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from birefnet_jax.models import BiRefNet
    from birefnet_jax.training._sharding import DataParallelMesh

_DEFAULT_LOSS_CONFIG = PixLossConfig.dis5k()


def _explicit_mesh_for(arr: jax.Array) -> AbstractMesh | None:
    """Return the array's ``AbstractMesh`` if any of its axes use ``AxisType.Explicit``."""
    sharding = jax.typeof(arr).sharding
    mesh = getattr(sharding, "mesh", None)
    if mesh is not None and any(axis_type is AxisType.Explicit for axis_type in mesh.axis_types):
        return mesh
    return None


def _run_auto_axes[TIn, TOut](
    fn: Callable[[TIn], TOut],
    arg: TIn,
    *,
    out_sharding: Any,
) -> TOut:
    """Invoke ``jax.sharding.auto_axes`` with a concrete callable signature for type checkers."""
    wrapped = cast("Callable[[TIn], TOut]", jax.sharding.auto_axes(fn, out_sharding=out_sharding))
    return wrapped(arg)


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


@nnx.jit(donate_argnames=("model", "optimizer", "ema_state"))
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
    updated outputs in-place without duplicating parameter memory. ``loss_config`` is
    passed as a JAX PyTree whose static metadata encodes only which terms are active,
    avoiding XLA recompilation when scalar loss weights decay across fine-tuning epochs.

    Args:
        model: Live :class:`BiRefNet` module updated in-place.
        optimizer: Flax ``nnx.Optimizer`` updated in-place.
        ema_state: Optional shadow EMA ``nnx.State`` (donated; use the returned state).
        images: Input RGB batch in NHWC ``(B, H, W, 3)``.
        masks: Target mask batch in NHWC ``(B, H, W, 1)`` with values in ``[0, 1]``.
        loss_config: PyTree :class:`PixLossConfig` loss weights.
        ema_decay: Scalar EMA decay rate for this step.
        cls_targets: Optional integer class labels ``(B,)`` for auxiliary classification.

    Returns:
        Tuple ``(metrics, next_ema_state)``.
    """
    explicit_mesh = _explicit_mesh_for(images)
    model_graphdef, model_state = nnx.split(model)
    opt_graphdef, opt_state = nnx.split(optimizer)
    loss_cfg_f32: PixLossConfig = jax.tree.map(
        lambda w: jnp.asarray(w, dtype=jnp.float32),
        loss_config,
    )

    def _run_step(
        args: tuple[
            nnx.State,
            nnx.State,
            nnx.State | None,
            jax.Array,
            jax.Array,
            PixLossConfig,
            float | jax.Array,
            jax.Array | None,
        ],
    ) -> tuple[
        nnx.State,
        nnx.State,
        nnx.State | None,
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        (
            cur_model_state,
            cur_opt_state,
            cur_ema_state,
            batch_images,
            batch_masks,
            cur_loss_cfg,
            decay,
            targets,
        ) = args
        mod = nnx.merge(model_graphdef, cur_model_state)
        opt = nnx.merge(opt_graphdef, cur_opt_state)

        def _loss_fn(m: BiRefNet) -> tuple[jax.Array, dict[str, jax.Array]]:
            out = m(batch_images, train=True)
            cls_logits = (out.class_logits,) if out.class_logits is not None else ()
            return compute_birefnet_loss(
                out.preds,
                batch_masks,
                gdt_preds=out.gdt_preds,
                gdt_labels=out.gdt_labels,
                cls_logits=cls_logits,
                cls_targets=targets,
                config=cur_loss_cfg,
            )

        (total_loss, breakdown), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
        grad_norm = optax.tree.norm(grads)
        opt.update(mod, grads)

        decay_arr = jnp.asarray(decay, dtype=jnp.float32)
        next_ema = (
            update_ema_state(cur_ema_state, mod, decay=decay_arr)
            if cur_ema_state is not None
            else None
        )
        raw_metrics = (
            total_loss,
            breakdown.get("loss_pix", total_loss),
            breakdown.get("loss_gdt", jnp.array(0.0, dtype=jnp.float32)),
            grad_norm,
            decay_arr,
        )
        return nnx.state(mod), nnx.state(opt), next_ema, raw_metrics

    packed_args = (
        model_state,
        opt_state,
        ema_state,
        images,
        masks,
        loss_cfg_f32,
        ema_decay,
        cls_targets,
    )
    if explicit_mesh is not None:
        replicated = NamedSharding(explicit_mesh, PartitionSpec())
        out_sharding = (
            jax.tree.map(lambda _: replicated, model_state),
            jax.tree.map(lambda _: replicated, opt_state),
            jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
            (replicated, replicated, replicated, replicated, replicated),
        )
        with jax.sharding.use_abstract_mesh(explicit_mesh):
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                _run_step,
                packed_args,
                out_sharding=out_sharding,
            )
    else:
        new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

    nnx.update(model, new_model_state)
    nnx.update(optimizer, new_opt_state)
    metrics = TrainStepMetrics(*raw_metrics)
    return metrics, next_ema


def _eval_forward_graphdef(
    model_graphdef: nnx.GraphDef[BiRefNet],
    model_state: nnx.State,
    images: jax.Array,
) -> jax.Array:
    """Single canonical deterministic eval forward pass supporting Explicit and Auto meshes."""
    explicit_mesh = _explicit_mesh_for(images)
    if explicit_mesh is not None:
        out_sharding = jax.typeof(images).sharding

        def _forward(args: tuple[nnx.State, jax.Array]) -> jax.Array:
            cur_state, batch_images = args
            mod = nnx.merge(model_graphdef, cur_state)
            out = mod(batch_images, train=False)
            return jax.nn.sigmoid(out.preds[-1].astype(jnp.float32))

        with jax.sharding.use_abstract_mesh(explicit_mesh):
            return _run_auto_axes(_forward, (model_state, images), out_sharding=out_sharding)

    mod = nnx.merge(model_graphdef, model_state)
    out = mod(images, train=False)
    return jax.nn.sigmoid(out.preds[-1].astype(jnp.float32))


@functools.partial(jax.jit, static_argnums=(0,))
def _eval_probs_from_graphdef(
    model_graphdef: nnx.GraphDef[BiRefNet],
    model_state: nnx.State,
    images: jax.Array,
) -> jax.Array:
    """Module-level JIT-cached eval step shared across validation intervals."""
    return _eval_forward_graphdef(model_graphdef, model_state, images)


@nnx.jit
def evaluate_birefnet_step(model: BiRefNet, images: jax.Array) -> jax.Array:
    """Run deterministic eval forward pass and return foreground probabilities ``(B, H, W, 1)``."""
    model_graphdef, model_state = nnx.split(model)
    return _eval_forward_graphdef(model_graphdef, model_state, images)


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
    eval_graphdef, eval_state = nnx.split(eval_mod)

    per_sample: list[SegmentationMetrics] = []

    for batch_idx, raw_batch in enumerate(eval_batches):
        if max_batches is not None and batch_idx >= max_batches:
            break
        if sharding is not None:
            batch = sharding.shard_batch(raw_batch)
            images = batch["image"]
        else:
            images = jnp.asarray(raw_batch["image"])
        probs = np.asarray(_eval_probs_from_graphdef(eval_graphdef, eval_state, images))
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
