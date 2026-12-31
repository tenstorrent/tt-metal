# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import ttnn
import ttml

from ttml.common.utils import (
    NON_SEQ_ITERABLES,
    is_positive_finite,
    validate_lora_dropout_and_rslora,
    validate_names,
    validate_positive_int,
)
from ttml.parallel import mark_partial, partial_axes

from .linear import (
    ColumnParallelLinear,
    LinearLayer,
    RowParallelLinear,
    gather_features,
    replicate_for_tp,
    row_segments,
    shard_features,
    sum_tp_partials,
)
from .module_base import AbstractModuleBase, ModuleDict, ModuleList
from .parameter import Parameter
from _ttml.modules import RunMode


@dataclass(frozen=True)
class LoraBlocks:
    """The row blocks of a fused linear layer, each a projection with its own LoRA adapter.

    A fused layer stacks several projections in its output rows, as Llama's ``qkv_linear`` stacks q, k and v.
    ``rows`` are the row counts of its blocks, in order, and ``adapted`` flags the blocks that get an adapter. Each of
    the ``n`` adapted blocks gets its own rank-``r`` pair ``A_i``, ``B_i``, as a separate projection would:
    ``lora_A`` stacks the ``A_i`` (``[n*r, in]``), and ``lora_B`` holds each ``B_i`` in its block's rows
    (``[out, r]``). The rows of the blocks that aren't adapted stay zero. Without blocks, a fused layer gets one
    adapter over all its rows, whose ``A`` its projections share.

    A column-parallel layer splits every block evenly across its TP devices, each device holding its share of each
    block in order (``[Q_d; K_d; V_d]``), as the layer's ``fused_segments`` declares. Its blocks must be those segments.
    """

    rows: tuple[int, ...]
    adapted: tuple[bool, ...]

    def __post_init__(self) -> None:
        if isinstance(self.rows, NON_SEQ_ITERABLES) or not isinstance(self.rows, Sequence):
            raise TypeError(f"LoraBlocks rows must be a sequence of positive ints, got {type(self.rows).__name__}")
        rows = [validate_positive_int(r, what="LoraBlocks rows") for r in self.rows]
        if isinstance(self.adapted, NON_SEQ_ITERABLES) or not isinstance(self.adapted, Sequence):
            raise TypeError(f"LoraBlocks adapted must be a sequence of bools, got {type(self.adapted).__name__}")
        adapted: list[bool] = []
        for a in self.adapted:
            if not isinstance(a, (bool, np.bool_)):
                raise TypeError(f"LoraBlocks adapted flags must be bools, got {type(a).__name__}")
            adapted.append(bool(a))
        object.__setattr__(self, "rows", tuple(rows))
        object.__setattr__(self, "adapted", tuple(adapted))
        if len(self.rows) != len(self.adapted):
            raise ValueError(f"LoraBlocks: {len(self.rows)} blocks of rows, {len(self.adapted)} adapted flags")
        if not any(self.adapted):
            raise ValueError("LoraBlocks: no block is adapted")


@dataclass
class LoraConfig:
    """Configuration for LoRA (Low-Rank Adaptation) injection.

    Attributes:
        rank: Rank of the low-rank decomposition (A and B matrices).
        alpha: Scaling numerator.  The effective scaling factor is
            ``alpha / sqrt(rank)`` when *use_rslora* is ``True``, else
            ``alpha / rank``.
        target_modules: List of regex patterns matched against fully-qualified
            module names.  Matching linear layers are replaced with their LoRA
            counterparts.
        use_rslora: Use rank-stabilized LoRA scaling (``alpha / sqrt(rank)``)
            instead of the original ``alpha / rank``.
        is_bias_trainable: If ``True``, bias parameters in matched layers remain
            trainable after injection.
        trainable_modules: List of name substrings; any parameter whose path
            contains one of these substrings is unfrozen after injection.  This
            is useful for keeping specific non-LoRA parameters trainable
            (e.g. layer norms).
        lora_dropout: Dropout probability applied to the LoRA input during
            training. If that input is replicated on one mesh axis and sharded
            on another, all devices share one mask and a warning is logged
            once (#55947).
        target_blocks: Keyword-only. Regex patterns, matched like
            *target_modules*, mapped to the blocks of the fused layers they
            match (see ``LoraBlocks``): each adapted block of such a layer gets
            its own adapter, as a separate projection would. A matching layer
            that no pattern here matches gets one adapter over all its rows.
            Supported on ``LinearLayer`` and ``ColumnParallelLinear`` (whose
            ``fused_segments`` must be the blocks' rows).
    """

    rank: int = 8
    alpha: float = 16.0
    target_modules: list[str] = field(default_factory=list)
    use_rslora: bool = False
    is_bias_trainable: bool = False
    trainable_modules: list[str] = field(default_factory=list)
    lora_dropout: float = 0.0
    verbose: bool = False
    target_blocks: dict[str, LoraBlocks] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        self.rank = validate_positive_int(self.rank, what="LoraConfig.rank")
        if not is_positive_finite(self.alpha):
            raise ValueError(f"LoraConfig.alpha must be a finite positive number, got {self.alpha!r}")
        self.alpha = float(self.alpha)
        self.lora_dropout = validate_lora_dropout_and_rslora(self.lora_dropout, self.use_rslora, prefix="LoraConfig.")
        for flag_name in ("is_bias_trainable", "verbose"):
            if not isinstance(getattr(self, flag_name), bool):
                raise TypeError(f"LoraConfig.{flag_name} must be bool, got {type(getattr(self, flag_name)).__name__}")
        self.target_modules = list(
            validate_names(
                self.target_modules, source="LoraConfig.target_modules", item_desc="regex strings", reject_non_seq=True
            )
        )
        self.trainable_modules = list(
            validate_names(
                self.trainable_modules,
                source="LoraConfig.trainable_modules",
                item_desc="module name substrings",
                reject_non_seq=True,
            )
        )
        if not isinstance(self.target_blocks, Mapping):
            raise TypeError(f"LoraConfig.target_blocks must be a mapping, got {type(self.target_blocks).__name__}")
        validated_blocks: dict[str, LoraBlocks] = {}
        for pattern, layer_blocks in self.target_blocks.items():
            if not isinstance(pattern, str):
                raise TypeError(f"LoraConfig.target_blocks keys must be str, got {type(pattern).__name__}")
            if not pattern:
                raise ValueError("LoraConfig.target_blocks keys must be non-empty strings")
            if not isinstance(layer_blocks, LoraBlocks):
                raise TypeError(
                    f"LoraConfig.target_blocks[{pattern!r}] must be a LoraBlocks, got {type(layer_blocks).__name__}"
                )
            validated_blocks[pattern] = layer_blocks
        self.target_blocks = validated_blocks


def _create_lora_A(in_features: int, rank: int, mapper=None):
    """Initialize LoRA A (down-projection) with kaiming uniform, shape (1, 1, rank, in_features)."""
    bound = 1.0 / np.sqrt(in_features)
    weight_np = np.random.uniform(
        low=-bound,
        high=bound,
        size=(1, 1, rank, in_features),
    ).astype(np.float32)
    return ttml.autograd.Tensor.from_numpy(weight_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)


def _create_lora_B(rank: int, out_features: int, mapper=None):
    """Initialize LoRA B (up-projection) with zeros, shape (1, 1, out_features, rank)."""
    weight_np = np.zeros((1, 1, out_features, rank), dtype=np.float32)
    return ttml.autograd.Tensor.from_numpy(weight_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)


def _constant(values: np.ndarray):
    """A ``(1, 1, rows, cols)`` replicated bf16 TILE ``ttnn.Tensor`` constant."""
    return ttml.autograd.Tensor.from_numpy(values[None, None], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()


def _create_block_constants(blocks: LoraBlocks, rank: int):
    """The constants that lay out a fused layer's ``lora_B`` block-diagonally (see ``LoraLinear``).

    ``expand`` ``(n*r, r)`` is ``n`` stacked identities (omitted when ``n == 1``): ``linear(lora_B, expand)`` is
    ``n`` copies of ``lora_B`` side by side. ``mask`` ``(out, n*r)`` is 1 where the rows of the ``j``-th adapted
    block meet columns ``j*r:(j+1)*r``, and 0 elsewhere. Returns ``None`` when there is a single all-adapted block.
    """
    slots = sum(blocks.adapted)
    if slots == 1 and all(blocks.adapted):
        return None
    expand = _constant(np.tile(np.eye(rank, dtype=np.float32), (slots, 1))) if slots > 1 else None
    mask = np.zeros((sum(blocks.rows), slots * rank), dtype=np.float32)
    start, slot = 0, 0
    for rows, adapted in zip(blocks.rows, blocks.adapted):
        if adapted:
            mask[start : start + rows, slot * rank : (slot + 1) * rank] = 1.0
            slot += 1
        start += rows
    return expand, _constant(mask)


def _block_constants(blocks: LoraBlocks, rank: int, shared: dict | None) -> tuple | None:
    """``_create_block_constants`` for *blocks*, made once per model: *shared* holds them by blocks and rank. A layer
    keeps them in a tuple, which is neither a parameter nor a buffer, so no checkpoint holds them: they never change,
    and on a column-parallel layer their shape depends on the TP size."""
    constants = shared if shared is not None else {}
    key = (blocks, rank)
    if key not in constants:
        constants[key] = _create_block_constants(blocks, rank)
    return constants[key]


def _validate_lora_blocks(blocks: LoraBlocks, out_features: int) -> None:
    if not isinstance(blocks, LoraBlocks):
        raise TypeError(f"blocks must be a LoraBlocks or None, got {type(blocks).__name__}")
    if sum(blocks.rows) != out_features:
        raise ValueError(f"LoraBlocks of {sum(blocks.rows)} rows for a layer of {out_features}")


def _check_blocks_are_the_segments(blocks: LoraBlocks, weight: Parameter, tp: int = 1) -> None:
    """``blocks`` must be the row segments the layer's weight declares, if it declares any: other rows would give
    each projection's adapter another projection's rows. Split over ``tp`` > 1 devices the layer must declare them,
    since they say how its rows sit per device."""
    declared = row_segments(weight)
    segments = tuple(size for _, size in declared) if declared is not None else None
    if (tp > 1 or segments is not None) and segments != blocks.rows:
        split = f": split over {tp} devices, that is how its rows sit per device" if tp > 1 else ""
        raise ValueError(
            f"LoraBlocks rows {blocks.rows} need the layer to declare the same fused_segments (it declares "
            f"{segments}){split}"
        )


def _block_diagonal(lora_B, constants: tuple | None):
    """``lora_B`` (``[out, r]``) laid out block-diagonally (``[out, n*r]``): each row keeps only its block's ``r``
    columns, so it adds up only what its own ``A_i`` produced."""
    if constants is None:
        return lora_B
    expand, mask = constants
    mask_t = ttml.autograd.create_tensor(mask, requires_grad=False)
    if expand is None:
        return ttml.ops.binary.mul(lora_B, mask_t)
    expand_t = ttml.autograd.create_tensor(expand, requires_grad=False)
    return ttml.ops.binary.mul(ttml.ops.linear.linear(lora_B, expand_t, None), mask_t)


def lora_b_layout(base_weight: Parameter) -> dict:
    """The checkpoint layout declarations of ``base_weight`` that describe its output rows (dim 2): a fused segment
    order and a padded vocab's logical extent. lora_B's rows add onto those rows shard by shard, so lora_B is laid out
    the same way and needs the same declarations to reshard across TP sizes."""
    declared = getattr(base_weight, "checkpoint_layout", None) or {}
    return {kind: value for kind, value in declared.items() if int(value[0]) in (2, -2)}


def lora_a_layout(base_weight: Parameter) -> dict:
    """The checkpoint layout declarations of ``base_weight`` that describe its input columns (dim 3), such as a fused
    segment order. Under row parallelism lora_A's columns are split like those columns, so it needs the same
    declarations to reshard across TP sizes."""
    declared = getattr(base_weight, "checkpoint_layout", None) or {}
    return {kind: value for kind, value in declared.items() if int(value[0]) in (3, -1)}


class LoraLinear(AbstractModuleBase):
    """LinearLayer with frozen base weights and a trainable low-rank path.

    Computes: linear(x, weight, bias) + linear(linear(x, lora_A), lora_B) * scaling

    With ``blocks``, the layer is fused and each adapted block has its own adapter (``LoraBlocks``). The update then
    takes ``lora_B`` laid out block-diagonally (``(out, n*r)``), so that block ``i``'s rows only see the columns of
    ``linear(x, lora_A)`` that ``A_i`` produces. It's built each forward from two constants (``_block_constants``),
    which ``shared`` (a dict) lets the layers of one model share. The masked entries get no gradient, so the rows of
    blocks that aren't adapted stay zero.
    """

    def __init__(
        self,
        base_layer: LinearLayer,
        config: LoraConfig,
        blocks: LoraBlocks | None = None,
        shared: dict | None = None,
    ):
        super().__init__()

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = config.rank
        self.blocks = blocks

        self.dropout_prob = config.lora_dropout
        self.scaling = config.alpha / math.sqrt(config.rank) if config.use_rslora else config.alpha / config.rank

        self.weight = base_layer.weight
        self.bias = base_layer.bias

        slots = 1
        self._block_constants = None
        if blocks is not None:
            _validate_lora_blocks(blocks, self.out_features)
            _check_blocks_are_the_segments(blocks, self.weight)
            slots = sum(blocks.adapted)
            self._block_constants = _block_constants(blocks, config.rank, shared)

        # Freeze weights
        self.weight.tensor.set_requires_grad(False)
        if self.bias is not None:
            self.bias.tensor.set_requires_grad(config.is_bias_trainable)

        self.lora_A = Parameter(_create_lora_A(self.in_features, slots * config.rank))
        self.lora_B = Parameter(_create_lora_B(config.rank, self.out_features))
        self.lora_A.checkpoint_layout = lora_a_layout(self.weight)
        self.lora_B.checkpoint_layout = lora_b_layout(self.weight)
        # A base layer copied across a mesh axis whose devices each see part of the data has partial gradients there
        # (ttml.parallel.mark_partial); the adapters see the same part, so theirs are partial too.
        for axis_name in partial_axes(self.weight.tensor):
            mark_partial(self.lora_A, axis_name)
            mark_partial(self.lora_B, axis_name)
        self._adapters_disabled = False

    def forward(self, x):
        bias = self.bias.tensor if self.bias is not None else None
        base = ttml.ops.linear.linear(x, self.weight.tensor, bias)
        if self._adapters_disabled:
            return base
        lora_input = x
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            lora_input = ttml.ops.dropout.dropout(x, self.dropout_prob)
        h = ttml.ops.linear.linear(lora_input, self.lora_A.tensor, None)
        lora_update = ttml.ops.linear.linear(h, self._lora_B(), None)
        return base + lora_update * self.scaling

    def _lora_B(self):
        return _block_diagonal(self.lora_B.tensor, self._block_constants)


class LoraColumnParallelLinear(AbstractModuleBase):
    """ColumnParallelLinear with frozen base weights and a trainable low-rank path.

    lora_A is replicated (full in_features).
    lora_B is column-sharded on dim 2 (out_features split across TP devices).

    With ``blocks`` each adapted block of the fused layer has its own adapter, as ``LoraLinear``'s do. Every device
    holds its share of each block's rows (``[Q_d; K_d; V_d]``, the layer's ``fused_segments``), so every device lays
    its rows of ``lora_B`` out block-diagonally with the same constants: those of the blocks divided by the TP size.
    """

    def __init__(
        self,
        base_layer: ColumnParallelLinear,
        config: LoraConfig,
        blocks: LoraBlocks | None = None,
        shared: dict | None = None,
    ):
        super().__init__()

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.gather_output = base_layer.gather_output
        self.sequence_parallel = base_layer.sequence_parallel
        self.replicate_input = base_layer.replicate_input
        self.axis_name = base_layer.axis_name
        self.cluster_axis = base_layer.cluster_axis
        self.rank = config.rank
        self.blocks = blocks

        self.dropout_prob = config.lora_dropout
        self.scaling = config.alpha / math.sqrt(config.rank) if config.use_rslora else config.alpha / config.rank

        self.weight = base_layer.weight
        self.bias = base_layer.bias

        slots = 1
        self._block_constants = None
        if blocks is not None:
            _validate_lora_blocks(blocks, self.out_features)
            tp = ttml.mesh().axis_size(self.axis_name)
            _check_blocks_are_the_segments(blocks, self.weight, tp)
            if any(rows % tp for rows in blocks.rows):
                raise ValueError(f"LoraBlocks rows {blocks.rows} do not split evenly over {tp} devices")
            slots = sum(blocks.adapted)
            local = LoraBlocks(tuple(rows // tp for rows in blocks.rows), blocks.adapted)
            self._block_constants = _block_constants(local, config.rank, shared)

        # Freeze weights
        self.weight.tensor.set_requires_grad(False)
        if self.bias is not None:
            self.bias.tensor.set_requires_grad(config.is_bias_trainable)

        self.lora_A = Parameter(_create_lora_A(self.in_features, slots * config.rank))
        # Its output feeds only this rank's rows of lora_B, so its gradient is a partial sum across tp.
        mark_partial(self.lora_A, self.axis_name)
        lora_B_mapper = ttml.mesh().axis_mapper(self.axis_name, tdim=2)
        self.lora_B = Parameter(_create_lora_B(config.rank, self.out_features, mapper=lora_B_mapper))
        # On a fused base layer lora_B's rows are in the same per-shard [Q_d | K_d | V_d] order as the base output's.
        self.lora_B.checkpoint_layout = lora_b_layout(self.weight)
        self._adapters_disabled = False

    def forward(self, x):
        bias_t = self.bias.tensor if self.bias is not None else None
        if self.replicate_input:
            x = replicate_for_tp(x, self.cluster_axis, self.sequence_parallel)
        base = ttml.ops.linear.linear(x, self.weight.tensor, bias_t)
        if self.gather_output:
            base = gather_features(base, self.cluster_axis)
        if self._adapters_disabled:
            return base
        # lora_A is replicated so it operates on the full input; lora_B is
        # column-sharded, producing a sharded update that must be gathered
        # whenever the base path is gathered.
        lora_input = x
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            lora_input = ttml.ops.dropout.dropout(x, self.dropout_prob)
        h = ttml.ops.linear.linear(lora_input, self.lora_A.tensor, None)
        lora_B = _block_diagonal(self.lora_B.tensor, self._block_constants)
        lora_update = ttml.ops.linear.linear(h, lora_B, None)
        if self.gather_output:
            lora_update = gather_features(lora_update, self.cluster_axis)
        return base + lora_update * self.scaling


class LoraRowParallelLinear(AbstractModuleBase):
    """RowParallelLinear with frozen base weights and a trainable low-rank path.

    lora_A is row-sharded on dim 3 (in_features split across TP devices).
    lora_B is replicated (full out_features).
    """

    def __init__(self, base_layer: RowParallelLinear, config: LoraConfig):
        super().__init__()

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.sequence_parallel = base_layer.sequence_parallel
        self.axis_name = base_layer.axis_name
        self.cluster_axis = base_layer.cluster_axis
        self.rank = config.rank

        self.dropout_prob = config.lora_dropout
        self.scaling = config.alpha / math.sqrt(config.rank) if config.use_rslora else config.alpha / config.rank

        self.weight = base_layer.weight
        self.bias = base_layer.bias

        # Freeze weights
        self.weight.tensor.set_requires_grad(False)
        if self.bias is not None:
            self.bias.tensor.set_requires_grad(config.is_bias_trainable)

        lora_A_mapper = ttml.mesh().axis_mapper(self.axis_name, tdim=3)
        self.lora_A = Parameter(_create_lora_A(self.in_features, config.rank, mapper=lora_A_mapper))
        self.lora_A.checkpoint_layout = lora_a_layout(self.weight)
        self.lora_B = Parameter(_create_lora_B(config.rank, self.out_features))
        self.lora_B.checkpoint_layout = lora_b_layout(self.weight)
        if self.sequence_parallel:
            # It multiplies the sequence-sharded sum, so like the base bias it sees only this rank's tokens.
            mark_partial(self.lora_B, self.axis_name)
        self._adapters_disabled = False

    def forward(self, x):
        x = shard_features(x, self.cluster_axis)
        base = ttml.ops.linear.linear(x, self.weight.tensor, None)
        base = sum_tp_partials(base, self.cluster_axis, self.sequence_parallel)
        if self.bias is not None:
            base = ttml.ops.binary.add(base, self.bias.tensor)
        if self._adapters_disabled:
            return base
        # lora_A is row-sharded (each device sees a slice of in_features), so its partial
        # projections are summed exactly like the base path's before the replicated lora_B.
        lora_input = x
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            lora_input = ttml.ops.dropout.dropout(x, self.dropout_prob)
        h = ttml.ops.linear.linear(lora_input, self.lora_A.tensor, None)
        h = sum_tp_partials(h, self.cluster_axis, self.sequence_parallel)
        lora_update = ttml.ops.linear.linear(h, self.lora_B.tensor, None)
        return base + lora_update * self.scaling


_LORA_MODULE_MAP: dict[type, type] = {
    ColumnParallelLinear: LoraColumnParallelLinear,
    RowParallelLinear: LoraRowParallelLinear,
    LinearLayer: LoraLinear,
}

# Modules whose forward passes raw ``wX.weight.tensor`` straight into fused ``ttml.ops.swiglu.swiglu`` and would
# silently skip LoRA adapters until their SwiGLU fallback lands (#70959). Checked by (module, qualname) to avoid
# importing ``ttml.models`` from ``ttml.modules``.
_UNSUPPORTED_LORA_PARENTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("ttml.models.deepseek.transformer", "DeepSeekMLP"),
        ("ttml.models.deepseek.moe", "Expert"),
    }
)


def _is_unsupported_lora_parent(module: AbstractModuleBase) -> bool:
    return any((cls.__module__, cls.__qualname__) in _UNSUPPORTED_LORA_PARENTS for cls in type(module).__mro__)


def merge_lora_weight(layer: AbstractModuleBase) -> ttnn.Tensor:
    """Compute effective merged weight ``W + scaling * (lora_B @ lora_A)`` on device without mutating ``layer.weight``.

    Handles ``LoraBlocks`` (block-diagonal fused adapters), FSDP-sharded base
    weights (all-gathering base axes on which adapters are replicated), and
    mixed-precision master weights. Scales the smaller low-rank factor prior to
    matmul and deallocates all transient device buffers.
    """
    base_orig = layer.weight.tensor.get_value()
    a_val = layer.lora_A.tensor.get_value()
    b_val = layer.lora_B.tensor.get_value()
    target_dtype = base_orig.dtype
    transients: list[ttnn.Tensor] = []

    try:
        if a_val.dtype != target_dtype:
            a_val = ttnn.typecast(a_val, target_dtype)
            transients.append(a_val)
        if b_val.dtype != target_dtype:
            b_val = ttnn.typecast(b_val, target_dtype)
            transients.append(b_val)

        constants = getattr(layer, "_block_constants", None)
        if constants is not None:
            expand, mask = constants
            if expand is not None:
                expand_t = expand
                if expand_t.dtype != target_dtype:
                    expand_t = ttnn.typecast(expand_t, target_dtype)
                    transients.append(expand_t)
                expanded = ttnn.matmul(b_val, expand_t, transpose_b=True)
                transients.append(expanded)
            else:
                expanded = b_val
            mask_t = mask
            if mask_t.dtype != target_dtype:
                mask_t = ttnn.typecast(mask_t, target_dtype)
                transients.append(mask_t)
            b_val = ttnn.multiply(expanded, mask_t)
            transients.append(b_val)

        scaling = float(layer.scaling)
        if scaling != 1.0:
            if math.prod(b_val.shape) <= math.prod(a_val.shape):
                b_val = ttnn.multiply(b_val, scaling)
                transients.append(b_val)
            else:
                a_val = ttnn.multiply(a_val, scaling)
                transients.append(a_val)

        delta = ttnn.matmul(b_val, a_val)
        transients.append(delta)

        base_w = base_orig
        if tuple(base_w.shape) != tuple(delta.shape):
            base_sharding = ttml.Sharding(base_w)
            delta_sharding = ttml.Sharding(delta)
            for ax in range(len(base_sharding.placements)):
                sdim = base_sharding.shard_dim(ax)
                if sdim is not None and delta_sharding.shard_dim(ax) is None:
                    base_w = ttml.core.distributed.all_gather(base_w, sdim, ax)
                    transients.append(base_w)
            if tuple(base_w.shape) != tuple(delta.shape):
                raise ValueError(
                    f"merge_lora_weight: base weight shape {tuple(base_w.shape)} != LoRA delta shape "
                    f"{tuple(delta.shape)} after gathering FSDP axes"
                )

        return ttnn.add(base_w, delta)
    finally:
        for t in transients:
            ttnn.deallocate(t)


class LoraModel(AbstractModuleBase):
    """Wraps a model, freezes its parameters, and injects LoRA adapters.

    Linear layers whose fully-qualified name matches any pattern in
    ``config.target_modules`` are replaced with their LoRA counterpart via
    ``_LORA_MODULE_MAP`` (``LinearLayer`` -> ``LoraLinear``,
    ``ColumnParallelLinear`` -> ``LoraColumnParallelLinear``, etc.).
    """

    def __init__(self, model: AbstractModuleBase, config: LoraConfig) -> None:
        super().__init__()
        self.model = model
        self.lora_config = config
        self._lora_layers: list[AbstractModuleBase] = []
        verbose = config.verbose

        if verbose and not config.target_modules:
            print("[LoRA] target_modules is empty. No injection will occur.")

        if verbose:
            print(
                f"[LoRA] Config: rank={config.rank}, alpha={config.alpha}, "
                f"targets={config.target_modules}, dropout={config.lora_dropout}, "
                f"use_rslora={config.use_rslora}, is_bias_trainable={config.is_bias_trainable}"
            )

        # Re-validate config (it is mutable) and compile patterns before freezing any base parameter.
        if not isinstance(config, LoraConfig):
            raise TypeError(f"config must be a LoraConfig, got {type(config).__name__}")
        config._validate()
        patterns = [re.compile(p) for p in config.target_modules]
        blocks = [(re.compile(p), layer_blocks) for p, layer_blocks in config.target_blocks.items()]

        if verbose:
            print("[LoRA] Freezing weights")
        for _, tensor in model.named_parameters():
            tensor.set_requires_grad(False)

        injected = self._inject(model, "", patterns, blocks, config, shared={})
        self.injected_modules: list[str] = list(injected)
        if verbose:
            print("[LoRA] Injecting LoRA")
            for name in injected:
                print(f"  - {name}")

        unmatched = [p.pattern for p in patterns if not any(p.search(name) for name in injected)]
        if unmatched:
            raise ValueError(f"[LoRA] target_modules pattern(s) matched no LinearLayer in the model: {unmatched}")
        unmatched = [p.pattern for p, _ in blocks if not any(p.search(name) for name in injected)]
        if unmatched:
            raise ValueError(f"[LoRA] target_blocks pattern(s) matched no layer LoRA was injected into: {unmatched}")

        if config.trainable_modules:
            self._unfreeze_trainable(model, config.trainable_modules)

        if verbose:
            unfrozen = [name for name, t in model.parameters().items() if t.get_requires_grad()]
            print("[LoRA] Unfreezing weights:")
            for name in unfrozen:
                print(f"  - {name}")

    def _inject(
        self,
        module: AbstractModuleBase,
        prefix: str,
        patterns: list[re.Pattern],
        blocks: list[tuple[re.Pattern, LoraBlocks]],
        config: LoraConfig,
        shared: dict,
    ) -> list[str]:
        """Recursively replace matching linear layers with their LoRA wrappers.

        ModuleList and ModuleDict require index/key-based assignment instead of
        ``setattr`` because their ``__setitem__`` maintains internal bookkeeping.
        """
        injected: list[str] = []
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name

            if any(p.search(full_name) for p in patterns):
                if _is_unsupported_lora_parent(module):
                    raise NotImplementedError(
                        f"Cannot apply LoRA to '{full_name}': {type(module).__name__} calls fused swiglu on raw "
                        "weight tensors and would silently skip LoRA adapters (tracked in #70959)"
                    )
                lora_cls = _LORA_MODULE_MAP.get(type(child))
                if lora_cls is None:
                    raise RuntimeError(
                        f"Cannot apply LoRA to '{full_name}': "
                        f"'{type(child).__name__}' is not a supported layer type. "
                        f"Supported: {', '.join(cls.__name__ for cls in _LORA_MODULE_MAP)}"
                    )
                matched_blocks = [(p.pattern, b) for p, b in blocks if p.search(full_name)]
                if len(matched_blocks) > 1:
                    matched_patterns = [pat for pat, _ in matched_blocks]
                    raise ValueError(
                        f"[LoRA] layer '{full_name}' matches multiple target_blocks patterns: {matched_patterns}"
                    )
                layer_blocks = matched_blocks[0][1] if matched_blocks else None
                if layer_blocks is None:
                    lora_layer = lora_cls(child, config)
                elif type(child) in (LinearLayer, ColumnParallelLinear):
                    lora_layer = lora_cls(child, config, layer_blocks, shared)
                else:
                    raise RuntimeError(
                        f"Cannot give '{full_name}' an adapter per block: target_blocks applies to LinearLayer and "
                        f"ColumnParallelLinear, not '{type(child).__name__}'"
                    )

                self._lora_layers.append(lora_layer)
                if isinstance(module, ModuleList):
                    module[int(name)] = lora_layer
                elif isinstance(module, ModuleDict):
                    module[name] = lora_layer
                else:
                    setattr(module, name, lora_layer)
                injected.append(full_name)
            elif isinstance(child, AbstractModuleBase):
                injected.extend(self._inject(child, full_name, patterns, blocks, config, shared))
        return injected

    @contextlib.contextmanager
    def disable_adapters(self) -> Iterator[None]:
        """Temporarily bypass all LoRA adapter branches so forward runs the frozen base model.

        Zero extra VRAM for reference/base log-probs (e.g. GRPO KL-to-base).
        Re-entrant: nested calls restore each layer's prior state on exit.
        """
        prev = [layer._adapters_disabled for layer in self._lora_layers]
        for layer in self._lora_layers:
            layer._adapters_disabled = True
        try:
            yield
        finally:
            for layer, was_disabled in zip(self._lora_layers, prev):
                layer._adapters_disabled = was_disabled

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        model = self.__dict__.get("model")
        if model is not None:
            return getattr(model, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @staticmethod
    def _unfreeze_trainable(model: AbstractModuleBase, trainable_modules: list[str]) -> None:
        """Unfreeze parameters whose full path starts with any of the given prefixes."""
        for param_path, tensor in model.parameters().items():
            if any(prefix in param_path for prefix in trainable_modules):
                tensor.set_requires_grad(True)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.model(*args, **kwargs)
