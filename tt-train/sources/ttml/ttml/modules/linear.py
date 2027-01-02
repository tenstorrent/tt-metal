# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from typing import Callable, Sequence
import math

import ttnn
import ttml

from ttml.common.utils import NON_SEQ_ITERABLES, validate_int_arg, validate_names, validate_positive_int
from ttml.parallel import SEQUENCE_DIM, mark_partial

from .module_base import AbstractModuleBase
from .parameter import Parameter


# How a tensor is laid out is read from its label, but a label cannot say that a tensor is a partial sum still to be
# added up across ranks: a placement is only Replicate or Shard (https://github.com/tenstorrent/tt-metal/issues/62347).
# A row-parallel matmul's output is such a sum, and so is the gradient a column-parallel matmul sends back to its input.
# sum_tp_partials and the backward of replicate_for_tp add them up.


def _input_layout_error(layer: str, x, expected: str, cluster_axis: int) -> ValueError:
    return ValueError(
        f"{layer} takes its input {expected} across mesh axis {ttml.mesh().axis_names[cluster_axis]!r}, but the input "
        f"is laid out as {ttml.Sharding.from_tensor(x).describe()}"
    )


def named_segments(fused_segments) -> tuple[tuple[str, int], ...]:
    """``fused_segments`` checked, as ``((name, size), ...)`` in row order: at least one segment, the names distinct
    non-empty strings, the sizes positive ints. A ``ValueError`` otherwise. Whether they fit a weight is checked where
    its shape is known, by ``ttml.distributed_checkpointing``."""
    what = f"fused_segments {fused_segments!r}"
    try:
        if isinstance(fused_segments, NON_SEQ_ITERABLES):
            raise TypeError(fused_segments)
        pairs = [tuple(segment) for segment in fused_segments]
    except TypeError:
        pairs = []
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError(
            f"{what} must name every segment: ((name, size), ...), e.g. (('q', 4096), ('k', 1024), ('v', 1024))"
        )
    try:
        names = validate_names(
            [name for name, _ in pairs], source="segment names", item_desc="names", reject_duplicates=True
        )
        sizes = tuple(validate_positive_int(size, what=f"the size of segment {name!r}") for name, size in pairs)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{what}: {err}") from None
    return tuple(zip(names, sizes))


def read_fused_declaration(declared) -> tuple[int, tuple[tuple[str, int], ...]]:
    """A ``"fused"`` declaration, ``(dim, ((name, size), ...))``, checked: an int dim and ``named_segments``. A
    ``ValueError`` otherwise. The one reader of the declaration, for the layers, ttml.distributed_checkpointing and
    export."""
    try:
        dim, segments = declared
        dim = validate_int_arg(dim, "the dim")
    except (TypeError, ValueError):
        raise ValueError(f"fused declaration {declared!r} is not (dim, ((name, size), ...)) with an int dim") from None
    return dim, named_segments(segments)


def fused_segments_of(param: Parameter) -> tuple[int, tuple[tuple[str, int], ...]] | None:
    """The fused segments ``param`` declares, ``(dim, ((name, size), ...))`` as ``read_fused_declaration`` reads
    them, or None when it declares none."""
    declared = (getattr(param, "checkpoint_layout", None) or {}).get("fused")
    return None if declared is None else read_fused_declaration(declared)


def row_segments(param: Parameter) -> tuple[tuple[str, int], ...] | None:
    """The fused segments ``param`` declares on its rows (dim 2 of a weight, or -2), as ``fused_segments_of`` reads
    them, or None when it declares none there."""
    declared = fused_segments_of(param)
    return declared[1] if declared is not None and declared[0] in (2, -2) else None


def _declare_fused(weight: Parameter, bias: Parameter | None, segments: tuple[tuple[str, int], ...] | None) -> None:
    """Record a fused weight's segments (``named_segments``) on it (output rows, dim 2) and on its bias (dim 3)."""
    if segments is None:
        return
    weight.checkpoint_layout = {"fused": (2, segments)}
    if bias is not None:
        bias.checkpoint_layout = {"fused": (3, segments)}


def replicate_for_tp(x, cluster_axis: int, sequence_parallel: bool):
    """Make ``x`` whole on every rank of ``cluster_axis``, for work that each rank does only its share of, such as a
    column-parallel matmul. The gradients the ranks send back are partial, so the backward sums them.

    ``x`` must be replicated across the axis or, under ``sequence_parallel``, sharded along the sequence. A sharded
    ``x`` is gathered."""
    if ttml.mesh().shape[cluster_axis] == 1:
        return x
    expected = SEQUENCE_DIM if sequence_parallel else None
    if ttml.sharding.shard_dim(x, cluster_axis) != expected:
        layout = "sharded along the sequence" if sequence_parallel else "replicated"
        raise _input_layout_error("A column-parallel layer", x, layout, cluster_axis)
    if sequence_parallel:
        return ttml.ops.distributed.all_gather(
            x, SEQUENCE_DIM, cluster_axis, ttml.ops.distributed.GradOutputType.SHARDED
        )
    return ttml.ops.distributed.broadcast(x, cluster_axis)


def shard_features(x, cluster_axis: int):
    if ttml.mesh().shape[cluster_axis] == 1:
        return x
    feature_dim = len(x.shape()) - 1
    dim = ttml.sharding.shard_dim(x, cluster_axis)
    if dim is None:
        return ttml.ops.distributed.scatter(x, feature_dim, cluster_axis)
    if dim != feature_dim:
        raise _input_layout_error("A row-parallel layer", x, "replicated or sharded along the features", cluster_axis)
    return x


def sum_tp_partials(x, cluster_axis: int, sequence_parallel: bool):
    """Add up the partial sums ``x`` holds on the ranks of ``cluster_axis``, such as a row-parallel matmul's outputs.

    The result is replicated across the axis or, under ``sequence_parallel``, sharded along the sequence."""
    if ttml.mesh().shape[cluster_axis] == 1:
        return x
    if sequence_parallel:
        return ttml.ops.distributed.reduce_scatter(x, SEQUENCE_DIM, cluster_axis)
    return ttml.ops.distributed.all_reduce(x, noop_backward=True, cluster_axis=cluster_axis)


def gather_features(x, cluster_axis: int):
    """All-gather ``x``'s last (feature) dim across ``cluster_axis``, e.g. a column-parallel layer's output.

    The result is consumed replicated, so the backward averages the ranks' gradients instead of summing them."""
    if ttml.mesh().shape[cluster_axis] == 1:
        return x
    feature_dim = len(x.shape()) - 1
    return ttml.ops.distributed.all_gather(x, feature_dim, cluster_axis, ttml.ops.distributed.GradOutputType.REPLICATED)


def _fsdp_gathers_in_matmul(weight: Parameter) -> bool:
    """Whether ``weight`` is still the shard FSDP left for the layer's matmul to gather (``fused_linear``)."""
    return getattr(weight, "_fsdp_fused_forward", False) and not getattr(weight, "_fsdp_gathered", False)


def _linear(x, weight: Parameter, bias_t):
    """``x @ weight^T + bias`` for a layer's weight.

    Under ``ttml.fsdp.fully_shard(fused_linear=True)`` the weight may still be this device's shard along the FSDP
    axis here, of its output features or of its input features: gather it over fabric while the matmul runs.
    """
    if _fsdp_gathers_in_matmul(weight):
        return ttml.ops.linear.sharded_weight_linear(
            x,
            weight.peek_tensor(),
            bias_t,
            weight._fsdp_axis,
            weight._fsdp_fused_dim,
            getattr(weight, "_fsdp_reduce_dtype", None),
        )
    return ttml.ops.linear.linear(x, weight.tensor, bias_t)


class LinearLayer(AbstractModuleBase):
    """Fully-connected linear layer: y = x @ W^T + b.

    Args:
        fused_segments: When the layer fuses several projections into one weight, each segment's name and output
            size, in row order; see ``ColumnParallelLinear``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        weight_init: Callable | None = None,
        bias_init: Callable | None = None,
        fused_segments: Sequence[tuple[str, int]] | None = None,
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.fused_segments = None if fused_segments is None else named_segments(fused_segments)

        if weight_init is None:
            k = math.sqrt(1.0 / in_features)
            weight_init = ttml.init.uniform(-k, k)
        if bias_init is None:
            k = math.sqrt(1.0 / in_features)
            bias_init = ttml.init.uniform(-k, k)

        weight_shape = (1, 1, out_features, in_features)
        self.weight = Parameter(weight_init(weight_shape))

        if has_bias:
            bias_shape = (1, 1, 1, out_features)
            self.bias = Parameter(bias_init(bias_shape))
        else:
            self.bias = None
        _declare_fused(self.weight, self.bias, self.fused_segments)

    def __reduce__(self):
        return (
            self.__class__,
            (self.in_features, self.out_features, self.bias is not None, None, None, self.fused_segments),
            self.__getstate__(),
        )

    def __getstate__(self):
        return {
            "weight": self.weight.tensor.to_numpy(ttnn.DataType.FLOAT32),
            "bias": self.bias.tensor.to_numpy(ttnn.DataType.FLOAT32) if self.bias is not None else None,
        }

    def __setstate__(self, state):
        ttml.autograd.assign_numpy(self.weight.tensor, state["weight"])
        if state["bias"] is not None:
            if self.bias is None:
                raise ValueError("LinearLayer bias was improperly initialized when deserializing from Pickle")
            ttml.autograd.assign_numpy(self.bias.tensor, state["bias"])

    def forward(self, x):
        """Compute linear projection of x."""
        bias_t = self.bias.tensor if self.bias is not None else None
        return _linear(x, self.weight, bias_t)


class ColumnParallelLinear(AbstractModuleBase):
    """Column-parallel linear layer.

    The weight matrix ``(out_features, in_features)`` is sharded along the
    *output-feature* (row) dimension — i.e. dim 2 in the 4-D layout
    ``(1, 1, out_features, in_features)`` — so each TP device holds
    ``out_features // tp_size`` rows.  The bias is similarly sharded on dim 3.

    Args:
        gather_output: If ``True`` an all-gather is inserted after the matmul so
            the output is replicated across TP devices (needed when the consumer
            expects an un-sharded tensor, e.g. the final LM-head projection).
        sequence_parallel: If ``True`` the input must arrive sharded along the sequence
            dimension across the TP axis (Megatron sequence parallelism), and an
            all-gather over the sequence dim reconstructs the full sequence before
            the matmul. Otherwise the input must be replicated.
        axis_name: Mesh axis used for tensor parallelism.
        fused_segments: When the layer fuses several projections into one weight
            (``[Q | K | V]``, ``[gate | up]``), each segment's name and global output
            size, in row order: ``(("q", 4096), ("k", 1024), ("v", 1024))``. Name each
            segment for the projection it holds, in the order the op that consumes the
            output reads them. Each segment is split evenly across the TP shards and
            shard ``d`` holds piece ``d`` of every segment, so the full weight's row
            order ``[Q_0 | K_0 | V_0 | Q_1 | ...]`` depends on the TP size. The
            declaration is recorded on the parameters, so ``ttml.distributed_checkpointing``
            can reshard the weight across TP sizes, and refuses to load a checkpoint
            whose segments are named or ordered differently; without it a checkpoint
            of a fused weight loads correctly only onto the same TP size.
        replicate_input: If ``False`` the caller has already run the input through
            ``replicate_for_tp`` and the layer uses it as it is. Several projections of
            one input can share that call, so one all-reduce in the backward sums all
            their input gradients.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        weight_init: Callable | None = None,
        bias_init: Callable | None = None,
        gather_output: bool = False,
        sequence_parallel: bool = False,
        axis_name: str = "tp",
        fused_segments: Sequence[tuple[str, int]] | None = None,
        replicate_input: bool = True,
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.gather_output = gather_output
        self.sequence_parallel = sequence_parallel
        self.replicate_input = replicate_input
        self.fused_sequence_parallel = False  # set by ttml.parallel.fuse_sequence_parallel
        self.axis_name = axis_name
        self.cluster_axis = ttml.mesh().axis_index(axis_name)
        fused_segments = None if fused_segments is None else named_segments(fused_segments)

        if weight_init is None:
            k = math.sqrt(1.0 / in_features)
            weight_init = ttml.init.uniform(-k, k)
        if bias_init is None:
            k = math.sqrt(1.0 / in_features)
            bias_init = ttml.init.uniform(-k, k)

        weight_shape = (1, 1, out_features, in_features)
        mesh = ttml.mesh()
        weight_mapper = mesh.axis_mapper(axis_name, tdim=2)
        self.weight = Parameter(weight_init(weight_shape, mapper=weight_mapper))

        if has_bias:
            bias_shape = (1, 1, 1, out_features)
            bias_mapper = mesh.axis_mapper(axis_name, tdim=3)
            self.bias = Parameter(bias_init(bias_shape, mapper=bias_mapper))
        else:
            self.bias = None
        _declare_fused(self.weight, self.bias, fused_segments)

    def forward(self, x):
        bias_t = self.bias.tensor if self.bias is not None else None
        # A matmul gathers one operand: where FSDP has it gather the weight, the sequence collective stays separate.
        if self.fused_sequence_parallel and not _fsdp_gathers_in_matmul(self.weight):
            if ttml.sharding.shard_dim(x, self.cluster_axis) != SEQUENCE_DIM:
                raise _input_layout_error("A column-parallel layer", x, "sharded along the sequence", self.cluster_axis)
            x = ttml.ops.linear.all_gather_linear(x, self.weight.tensor, bias_t, self.cluster_axis)
        else:
            if self.replicate_input:
                x = replicate_for_tp(x, self.cluster_axis, self.sequence_parallel)
            x = _linear(x, self.weight, bias_t)
        if self.gather_output:
            x = gather_features(x, self.cluster_axis)
        return x


class RowParallelLinear(AbstractModuleBase):
    """Row-parallel linear layer.

    The weight matrix ``(out_features, in_features)`` is sharded along the
    *input-feature* (column) dimension — i.e. dim 3 in the 4-D layout
    ``(1, 1, out_features, in_features)`` — so each TP device holds
    ``in_features // tp_size`` columns.  The bias is replicated (not sharded)
    because it is added after the all-reduce that sums partial products.

    It takes its input sharded along the features, or replicated.

    Args:
        sequence_parallel: If ``True`` the partial matmul outputs are combined with a
            sequence reduce-scatter (Megatron sequence parallelism) instead of an
            all-reduce: this sums the partial products across TP *and* shards the
            result along the sequence, leaving the residual stream sequence-sharded.
        axis_name: Mesh axis used for tensor parallelism.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        weight_init: Callable | None = None,
        bias_init: Callable | None = None,
        sequence_parallel: bool = False,
        axis_name: str = "tp",
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.sequence_parallel = sequence_parallel
        self.fused_sequence_parallel = False  # set by ttml.parallel.fuse_sequence_parallel
        self.axis_name = axis_name
        self.cluster_axis = ttml.mesh().axis_index(axis_name)

        if weight_init is None:
            k = math.sqrt(1.0 / in_features)
            weight_init = ttml.init.uniform(-k, k)
        if bias_init is None:
            k = math.sqrt(1.0 / in_features)
            bias_init = ttml.init.uniform(-k, k)

        weight_shape = (1, 1, out_features, in_features)
        weight_mapper = ttml.mesh().axis_mapper(axis_name, tdim=3)
        self.weight = Parameter(weight_init(weight_shape, mapper=weight_mapper))

        if has_bias:
            bias_shape = (1, 1, 1, out_features)
            self.bias = Parameter(bias_init(bias_shape))
            if sequence_parallel:
                # Added after the reduce-scatter, it sees only this rank's tokens.
                mark_partial(self.bias, axis_name)
        else:
            self.bias = None

    def forward(self, x):
        x = shard_features(x, self.cluster_axis)
        if self.fused_sequence_parallel and not _fsdp_gathers_in_matmul(self.weight):
            x = ttml.ops.linear.reduce_scatter_linear(x, self.weight.tensor, self.cluster_axis)
        else:
            x = _linear(x, self.weight, None)
            x = sum_tp_partials(x, self.cluster_axis, self.sequence_parallel)
        if self.bias is not None:
            x = ttml.ops.binary.add(x, self.bias.tensor)
        return x
