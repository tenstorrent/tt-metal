# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel strategy for TTML models, the marker for parameters with partial gradients, and the cross-entropy
loss for logits that tensor parallelism may leave sharded along the vocab."""

from __future__ import annotations

from enum import Enum
from typing import Any

import ttml
from ttml.modules.module_base import AbstractModuleBase
from ttml.modules.parameter import Parameter

# Activations flow as 4-D ``(B, 1, S, H)`` tensors; sequence parallelism shards dim 2 across the tp axis.
SEQUENCE_DIM = 2


class TPStrategy(Enum):
    """How tensor parallelism is applied to a model.

    - ``NONE``            -- no tensor parallelism (single device / DP / FSDP only).
    - ``TENSOR``          -- Megatron tensor parallelism: activations are replicated across
      the ``tp`` axis between the sharded matmuls (all-reduce / broadcast).
    - ``TENSOR_SEQUENCE`` -- tensor parallelism **plus** Megatron sequence parallelism: the
      residual stream is sharded along the sequence across the ``tp`` axis in the
      norm/dropout/residual regions (reduce-scatter / all-gather). Requires a ``tp`` axis.
    """

    NONE = "none"
    TENSOR = "tensor"
    TENSOR_SEQUENCE = "tensor_sequence"

    @classmethod
    def from_flags(cls, enable_tp: bool, *, enable_sp: bool = False) -> "TPStrategy":
        """Map the ``(enable_tp, enable_sp)`` device-config flags to a strategy.

        Sequence parallelism shards the tensor-parallel residual stream, so it requires
        tensor parallelism; ``enable_sp`` without ``enable_tp`` is rejected here.
        """
        if enable_sp and not enable_tp:
            raise ValueError("enable_sp (sequence parallelism) requires enable_tp (tensor parallelism)")
        if not enable_tp:
            return cls.NONE
        return cls.TENSOR_SEQUENCE if enable_sp else cls.TENSOR

    @property
    def tensor_parallel(self) -> bool:
        """True if any tensor parallelism is active (``TENSOR`` or ``TENSOR_SEQUENCE``)."""
        return self is not TPStrategy.NONE

    @property
    def sequence_parallel(self) -> bool:
        """True if Megatron sequence parallelism is active (``TENSOR_SEQUENCE``)."""
        return self is TPStrategy.TENSOR_SEQUENCE


def fuse_sequence_parallel(model: AbstractModuleBase) -> list[str]:
    """Fuse the sequence collective of ``model``'s sequence-parallel linear layers into their matmul; returns the
    dotted names of the layers it marked.

    A fused column-parallel layer gathers its sequence-sharded input over fabric while its matmul runs, and a fused
    row-parallel layer sums its partial outputs and scatters them along the sequence while its matmul runs
    (``ttml.ops.linear.all_gather_linear`` / ``reduce_scatter_linear``), instead of an all-gather before and a
    reduce-scatter after.

    Only ``ColumnParallelLinear`` and ``RowParallelLinear`` themselves are marked, not layers with a forward of their
    own such as the LoRA ones, and only across more than one device. A column-parallel layer whose caller gathers its
    input (``replicate_input=False``) has no collective of its own and is skipped. A marked layer still runs the
    separate collective where the fused ops cannot run: on an axis of more than 2 devices that is not a ring, or with
    rows or features that are not whole tiles per device.

    Eligible ``ColumnParallelLinear`` and ``RowParallelLinear`` layers already enable ``fused_sequence_parallel`` by
    default at construction; call this helper to re-enable it on a model where it was turned off. If called after
    ``ttml.fsdp.fully_shard`` on a layer where FSDP marked the weight for ``fused_linear``, SP takes precedence and
    the weight returns to FSDP's pre-forward gather. Non-SP linears (e.g. ``LinearLayer`` or
    ``replicate_input=False``) stay FSDP-fused.
    """
    from ttml.modules.linear import ColumnParallelLinear, RowParallelLinear

    fsdp_states = [
        (prefix, mod._fsdp_state)
        for prefix, mod in model.named_modules()
        if getattr(mod, "_fsdp_state", None) is not None
    ]

    fused = []
    for name, layer in model.named_modules():
        if (
            type(layer) in (ColumnParallelLinear, RowParallelLinear)
            and layer.sequence_parallel
            and ttml.mesh().shape[layer.cluster_axis] > 1
            and getattr(layer, "replicate_input", True)
        ):
            if getattr(layer.weight, "_fsdp_fused_forward", False):
                layer.weight._fsdp_fused_forward = False
                weight_name = f"{name}.weight" if name else "weight"
                for prefix, state in fsdp_states:
                    if prefix and not weight_name.startswith(f"{prefix}."):
                        continue
                    rel = weight_name[len(prefix) + 1 :] if prefix else weight_name
                    if rel in state.fused_linear:
                        state.fused_linear.remove(rel)
                        break
            layer.fused_sequence_parallel = True
            fused.append(name)
    return fused


def mark_partial(target: Parameter | AbstractModuleBase, axis_name: str) -> None:
    """Mark a parameter, or every parameter of a module, as having a partial gradient across mesh axis ``axis_name``.

    Such a parameter is replicated across the axis, but each rank sees only part of the data.
    Each rank's gradient is then a partial sum, and :func:`ttml.sync_gradients` adds them up. The mark says what the
    gradient's label cannot, since a placement is only Replicate or Shard
    (https://github.com/tenstorrent/tt-metal/issues/62347).
    Mark a module only if all its parameters are replicated on the axis.
    """
    if isinstance(target, Parameter):
        target.add_post_materialize_callback(lambda p: _add_partial_axis(p.peek_tensor(), axis_name))
        return
    for _, module in target.named_modules():
        if isinstance(module, AbstractModuleBase):
            for value in vars(module).values():
                if isinstance(value, Parameter):
                    mark_partial(value, axis_name)


def partial_axes(param_tensor: Any) -> frozenset[str]:
    """The names of the mesh axes :func:`mark_partial` marked this parameter tensor with."""
    return getattr(param_tensor, "_partial_axes", frozenset())


def _add_partial_axis(param_tensor: Any, axis_name: str) -> None:
    param_tensor._partial_axes = partial_axes(param_tensor) | {axis_name}


def cross_entropy_loss(
    logits: ttml.autograd.Tensor, targets: ttml.autograd.Tensor, reduce: ttml.ops.ReduceType, *, axis_name: str = "tp"
) -> ttml.autograd.Tensor:
    """Cross-entropy of LM logits, however the LM head laid them out across mesh axis ``axis_name``.

    Vocab-sharded logits (from a column-parallel head that does not gather its output) go to
    ``ttml.ops.distributed.vocab_parallel_cross_entropy_loss``. Logits that hold the whole vocab on every device go to
    ``ttml.ops.loss.cross_entropy_loss``. The layout is read from the logits' label. Logits sharded along any other dim
    are refused by the vocab-parallel loss. Logits sharded along the vocab on any other axis, or on a mesh not opened
    with ``ttml.open_device_mesh``, raise ``ValueError``.
    """
    mesh = ttml.maybe_mesh()
    if mesh is not None and mesh.has_axis(axis_name) and mesh.axis_size(axis_name) > 1:
        axis = mesh.axis_index(axis_name)
        if ttml.sharding.shard_dim(logits, axis) is not None:
            return ttml.ops.distributed.vocab_parallel_cross_entropy_loss(
                logits, targets, cluster_axis=axis, reduce=reduce
            )
    vocab_dim = len(logits.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape) - 1
    mesh_shape = ttml.autograd.AutoContext.get_instance().get_device().shape
    for axis, size in enumerate(mesh_shape):
        if size > 1 and ttml.sharding.shard_dim(logits, axis) == vocab_dim:
            raise ValueError(
                f"cross_entropy_loss: the logits are vocab-sharded on mesh axis {axis}, not on a {axis_name!r} axis "
                f"of a mesh from ttml.open_device_mesh. Use ttml.ops.distributed.vocab_parallel_cross_entropy_loss "
                f"with cluster_axis={axis}."
            )
    return ttml.ops.loss.cross_entropy_loss(logits, targets, reduce)
