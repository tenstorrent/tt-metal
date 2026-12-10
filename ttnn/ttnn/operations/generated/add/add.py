# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""add: `out = a + b` elementwise (torch.add), as one Metal 2.0 ProgramSpec dispatch on Quasar.

The program of a call is one of these regimes (add_program_artifacts.select_regime()):

- `interleaved_stream`: the output's tile pages split into ranges over every cluster of the core set, streamed
  through three rings by a reader, an FPU add per tile, and a writer.
- `broadcast_resident_operand`, for every broadcast between two tensors: blocks of tile-rows against a resident row
  slice or scalar tile, or a streamed column tile, of the smaller operand; the FPU add with srcB broadcast (on the
  vector unit for float32 and for a column beside a row).
- `sharded_in_place`, for tensors sharded alike: the shard grid is the core set, a cluster's block its whole shard,
  the rings borrowed from the shards.
- `number_operand`, for a Python number b: a constant tile the reader builds itself, added with a scalar broadcast,
  on the stream split or in place.
- `row_major_tilize`, for a row-major operand beside a tile one: its rows gathered per tile-row unit, tilized on
  the NEO, then the stream path's add; and for two row-major operands, or one beside a number: their rows gathered
  into pseudo-tiles, added, scattered back as rows of a row-major result.
- `valid_rows`, for two tensors whose tile pages hold at most 16 valid rows: only those rows move.

The properties of a call: axes.py. Host program: add_program_artifacts.py. Kernels: kernels/.
"""

from __future__ import annotations

import contextlib
import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, SupportRefusal, UnsupportedAxisValue

from .add_program_artifacts import (
    TILE_HW,
    core_set_for,
    create_program_artifacts,
    first_cores,
    select_regime,
    tile_view,
)
from .axes import AXES, MX, activation_names, call_axes, is_number


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io (tensor_indices: name ->
    index in io)."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS: the properties of a call derived from its shapes and its arguments (axes.py).
# ---------------------------------------------------------------------------

INPUT_TAGGERS = AXES

# ---------------------------------------------------------------------------
# 2. SUPPORTED: the values of each property of a call that the op accepts.
#
#    Operands: bfloat16, float32 and the eight MX block formats, in tile layout or (bfloat16 and float32: an MX
#    tensor has no row-major form) row-major; ranks 1 to 8; of one shape, or broadcast within the last six
#    dimensions (over rows, over columns, over both, over leading dimensions), or a Python number as the second
#    operand; with or without elements ("volume"). Each operand interleaved in DRAM or in L1, or height-, width- or
#    block-sharded in L1, the second placed like the first or apart from it ("b_memory"), in the first's layout or
#    in the other one ("b_layout").
#    Result: of the dtype asked for with `dtype` (bfloat16, float32, an MX type), else the operands'; placed where
#    `memory_config` says (interleaved in DRAM or L1; sharded in L1 with the shard spec given, or, "L1/auto", with
#    one the op derives), else like the operands; allocated by the op, or written into a tensor of the caller's
#    ("given") or into the first operand ("a").
#    Fused activations on the sum and on each operand: one RELU, or any list ("chain") of RELU, SILU, GELU, TANH,
#    SIGMOID and SQUARE.
#    Accumulator: the 32-bit DEST or the 16-bit one (float32 operands only with the 32-bit one, EXCLUSIONS).
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, *MX],
    "fp32_dest_acc_en": [True, False],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "memory_config": ["DRAM", "L1"],
    "sharding": ["interleaved", "height", "width", "block"],
    "b_memory": ["same", "DRAM", "L1", "L1/height", "L1/width", "L1/block"],
    "b_layout": ["same", "other"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "rank": [1, 2, 3, 4, 5, 6, 7, 8],
    "broadcast": ["none", "over_h", "over_w", "over_hw", "over_leading", "number"],
    "volume": ["nonzero", "zero"],
    "output_dtype": [None, ttnn.bfloat16, ttnn.float32, *MX],
    "memory_argument": [None, "DRAM", "L1/width", "L1", "L1/height", "L1/block", "L1/auto"],
    "output_tensor": [None, "given", "a"],
    "activation": [None, "relu", "chain"],
    "a_activation": [None, "relu", "chain"],
    "b_activation": [None, "relu", "chain"],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses.
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # float32 operands with a 16-bit DEST are legal but lossy: refused.
    {"dtype": ttnn.float32, "fp32_dest_acc_en": False},
    # A row-major operand beside a tile one is added only where both have one shape: a broadcast of a tile operand
    # is not read on that path (two row-major operands are broadcast by their gather).
    *({"b_layout": "other", "broadcast": broadcast} for broadcast in ("over_h", "over_w", "over_hw", "over_leading")),
    # Two row-major operands where one has a single column beside a wider result (over_w, over_hw) are
    # tilized, added with a column broadcast and untilized on the NEO, and the untilize reads the sum back. A float32
    # sum of bfloat16 operands cannot be read back exactly there (UnpackToDest is kernel-wide on Quasar and a bfloat16
    # ring cannot be unpacked to DEST; the source registers keep 19 bits).
    *(
        {
            "layout": ttnn.ROW_MAJOR_LAYOUT,
            "b_layout": "same",
            "dtype": ttnn.bfloat16,
            "output_dtype": ttnn.float32,
            "broadcast": broadcast,
        }
        for broadcast in ("over_w", "over_hw")
    ),
]

# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------

# Broadcasting reaches the last six dimensions only.
_BROADCAST_DIMS = 6


def default_compute_kernel_config():
    """What `compute_kernel_config=None` means: HiFi4, a 32-bit accumulator, no approximation."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


def _resolve_compute_config(compute_kernel_config):
    """The call's config as a ttnn.ComputeConfigDescriptor; None is default_compute_kernel_config().
    No field value is refused here: fp32_dest_acc_en is a property of the call, checked with the others."""
    if compute_kernel_config is None:
        return default_compute_kernel_config()
    if isinstance(compute_kernel_config, ttnn.ComputeConfigDescriptor):
        return compute_kernel_config
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=compute_kernel_config.math_fidelity,
        fp32_dest_acc_en=bool(compute_kernel_config.fp32_dest_acc_en),
        math_approx_mode=bool(compute_kernel_config.math_approx_mode),
    )


def _broadcast_shape(a_shape, b_shape):
    """torch's broadcast shape, within the last six dimensions."""
    import torch

    try:
        shape = tuple(torch.broadcast_shapes(a_shape, b_shape))
    except RuntimeError as err:
        raise ValueError(f"add: shapes {list(a_shape)} and {list(b_shape)} do not broadcast") from err
    n = len(shape)
    a_full = (1,) * (n - len(a_shape)) + tuple(a_shape)
    b_full = (1,) * (n - len(b_shape)) + tuple(b_shape)
    if a_full[: max(0, n - _BROADCAST_DIMS)] != b_full[: max(0, n - _BROADCAST_DIMS)]:
        raise ValueError(
            f"add: shapes {list(a_shape)} and {list(b_shape)} differ outside the last {_BROADCAST_DIMS} dimensions"
        )
    return shape


def _strip_leading_ones(shape):
    shape = tuple(shape)
    while len(shape) > 1 and shape[0] == 1:
        shape = shape[1:]
    return shape


def _check_on_device(name, tensor):
    """An operand must be a device tensor whose buffer is allocated."""
    if tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise ValueError(f"add: {name} is not on the device")
    if not tensor.is_allocated():
        raise ValueError(f"add: {name}'s buffer was deallocated")


def validate(
    input_tensor_a,
    input_tensor_b,
    *,
    dtype=None,
    memory_config=None,
    output_tensor=None,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    sub_core_grids=None,
    sub_device_id=None,
    compute_kernel_config=None,
):
    """Refuse a malformed call with ValueError / TypeError, then anything outside SUPPORTED or inside EXCLUSIONS
    with NotImplementedError (UnsupportedAxisValue / ExcludedCell). Returns (axes, compute config).

    Never reads math_fidelity or math_approx_mode, nor sub_core_grids / sub_device_id beyond refusing the two
    together (they say where the op runs, not what it computes)."""
    # The first operand must be a tensor, the second a tensor or a number.
    if not isinstance(input_tensor_a, ttnn.Tensor):
        raise TypeError(f"add: input_tensor_a must be a ttnn.Tensor, got {type(input_tensor_a).__name__}")
    number = is_number(input_tensor_b)
    if not number and not isinstance(input_tensor_b, ttnn.Tensor):
        raise TypeError(f"add: input_tensor_b must be a ttnn.Tensor or a number, got {type(input_tensor_b).__name__}")
    # Tensors must be on the device, allocated.
    _check_on_device("input_tensor_a", input_tensor_a)
    if not number:
        _check_on_device("input_tensor_b", input_tensor_b)
    if output_tensor is not None:
        if not isinstance(output_tensor, ttnn.Tensor):
            raise TypeError(f"add: output_tensor must be a ttnn.Tensor, got {type(output_tensor).__name__}")
        _check_on_device("output_tensor", output_tensor)
    # One way of naming the cores, not two.
    if sub_core_grids is not None and sub_device_id is not None:
        raise ValueError("add: give sub_core_grids or sub_device_id, not both")

    config = _resolve_compute_config(compute_kernel_config)
    # Every property of the call; raises TypeError for a memory_config that is no memory config.
    axes = call_axes(
        input_tensor_a,
        input_tensor_b,
        dtype=dtype,
        memory_config=memory_config,
        output_tensor=output_tensor,
        activations=activations,
        input_tensor_a_activations=input_tensor_a_activations,
        input_tensor_b_activations=input_tensor_b_activations,
        fp32_dest_acc_en=config.fp32_dest_acc_en,
    )

    # Malformed calls, before the support check.
    a_shape = tuple(input_tensor_a.shape)
    b_shape = () if number else tuple(input_tensor_b.shape)
    out_shape = _broadcast_shape(a_shape, b_shape)
    if not number and input_tensor_b.dtype != input_tensor_a.dtype:
        raise ValueError(f"add: operands of two dtypes, {input_tensor_a.dtype} and {input_tensor_b.dtype}")
    if output_tensor is not None:
        if dtype is not None and output_tensor.dtype != dtype:
            raise ValueError(f"add: dtype={dtype} but output_tensor has {output_tensor.dtype}")
        if _strip_leading_ones(output_tensor.shape) != _strip_leading_ones(out_shape):
            raise ValueError(
                f"add: output_tensor has shape {list(output_tensor.shape)}, the result's is {list(out_shape)}"
            )
        # A row-major output tensor, and an output tensor beside two row-major operands, are refused whatever
        # SUPPORTED says, as calls the op does not support (a NotImplementedError).
        if output_tensor.layout != ttnn.TILE_LAYOUT:
            raise SupportRefusal("add: a row-major output_tensor is refused")
        both_row_major = input_tensor_a.layout == ttnn.ROW_MAJOR_LAYOUT and (
            number or input_tensor_b.layout == ttnn.ROW_MAJOR_LAYOUT
        )
        if both_row_major:
            raise SupportRefusal("add: output_tensor is refused where both operands are row-major")
        # The caller's tensor's dtype is the result's. With no `dtype` argument the output_dtype property
        # reads None, so a tensor of a dtype other than the operands' is checked here as that output dtype.
        if (
            dtype is None
            and output_tensor.dtype != input_tensor_a.dtype
            and output_tensor.dtype not in SUPPORTED["output_dtype"]
        ):
            raise UnsupportedAxisValue(
                f"add: an output_tensor of dtype {output_tensor.dtype} beside {input_tensor_a.dtype} operands is "
                f"output_dtype={output_tensor.dtype}, not in SUPPORTED {SUPPORTED['output_dtype']}"
            )

    # An MX `dtype` where the result would be row-major (both operands row-major, or the first beside a
    # number, and no output_tensor) is refused: an MX tensor has no row-major form.
    if dtype in MX and output_tensor is None:
        both_row_major = input_tensor_a.layout == ttnn.ROW_MAJOR_LAYOUT and (
            number or input_tensor_b.layout == ttnn.ROW_MAJOR_LAYOUT
        )
        if both_row_major:
            raise SupportRefusal(f"add: dtype={dtype} with a row-major result is refused")

    # The support check.
    for axis, allowed in SUPPORTED.items():
        if axes.get(axis) not in allowed:
            raise UnsupportedAxisValue(f"add: {axis}={axes.get(axis)!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"add: unsupported combination: {exc}")
    return axes, config


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def add(
    input_tensor_a: ttnn.Tensor,
    input_tensor_b: ttnn.Tensor | float,
    *,
    dtype: ttnn.DataType = None,
    memory_config: "ttnn.MemoryConfig" = None,
    output_tensor: ttnn.Tensor = None,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    sub_core_grids=None,
    sub_device_id=None,
    queue_id: int = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    """`input_tensor_a + input_tensor_b`, element by element (torch.add)."""
    axes, config = validate(
        input_tensor_a,
        input_tensor_b,
        dtype=dtype,
        memory_config=memory_config,
        output_tensor=output_tensor,
        activations=activations,
        input_tensor_a_activations=input_tensor_a_activations,
        input_tensor_b_activations=input_tensor_b_activations,
        sub_core_grids=sub_core_grids,
        sub_device_id=sub_device_id,
        compute_kernel_config=compute_kernel_config,
    )
    device = input_tensor_a.device()
    b_shape = () if is_number(input_tensor_b) else tuple(input_tensor_b.shape)
    out_shape = list(_broadcast_shape(tuple(input_tensor_a.shape), b_shape))
    core_set = core_set_for(device, sub_core_grids, sub_device_id)
    # Dispatch on the queue asked for.
    queue = ttnn.command_queue(queue_id) if queue_id is not None else contextlib.nullcontext()
    with queue:
        if axes["volume"] == "zero":
            # A result without elements is allocated (shape, dtype, layout, placement) and no program runs: there
            # is nothing to read, add or write.
            return (
                output_tensor
                if output_tensor is not None
                else ttnn.allocate_tensor_on_device(
                    _result_spec(input_tensor_a, input_tensor_b, dtype, memory_config, out_shape, core_set), device
                )
            )
        if output_tensor is not None:
            # The program writes into the caller's tensor, whose dtype and placement are the result's
            # whatever `memory_config` says; nothing is allocated. The program sees it in the result's shape.
            output = _as_result_shape(output_tensor, out_shape)
        else:
            output = ttnn.allocate_tensor_on_device(
                _result_spec(input_tensor_a, input_tensor_b, dtype, memory_config, out_shape, core_set), device
            )
        acts = _activations_of(activations, input_tensor_a_activations, input_tensor_b_activations)
        regime = select_regime(axes["broadcast"], (input_tensor_a, input_tensor_b, output), core_set, activations=acts)
        result = _dispatch(input_tensor_a, input_tensor_b, output, config, core_set, regime=regime, activations=acts)
    # The caller's own object comes back, with the shape it had.
    return result if output_tensor is None else output_tensor


def _row_major_result(input_tensor_a, input_tensor_b):
    """The result the op allocates is row-major where both operands are (a number beside a row-major tensor
    counts as row-major); it is in tile layout otherwise (and wherever the caller gives `output_tensor`)."""
    return input_tensor_a.layout == ttnn.ROW_MAJOR_LAYOUT and (
        is_number(input_tensor_b) or input_tensor_b.layout == ttnn.ROW_MAJOR_LAYOUT
    )


def _result_spec(input_tensor_a, input_tensor_b, dtype, memory_config, out_shape, core_set):
    """The TensorSpec of a result the op allocates: its dtype, layout and placement."""
    row_major = _row_major_result(input_tensor_a, input_tensor_b)
    return ttnn.TensorSpec(
        ttnn.Shape(out_shape),
        _result_dtype(input_tensor_a, dtype),
        ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT,
        memory_config=_result_memory_config(
            input_tensor_a, input_tensor_b, memory_config, out_shape, core_set, row_major
        ),
    )


def _as_result_shape(output_tensor, out_shape):
    """The caller's tensor as the program sees it, in the result's shape. A tensor whose shape differs from it by
    leading 1s only (validate()) is viewed in the result's shape: the last two dimensions do not change, so
    the page grid is the same and the view is metadata over the same buffer (no program runs)."""
    if list(output_tensor.shape) == list(out_shape):
        return output_tensor
    return ttnn.experimental.view(output_tensor, list(out_shape))


def _activations_of(*lists):
    """The three activation lists (the sum's, a's, b's) as tuples of names in order, read with
    axes.activation_names (validate() has refused anything but the six activations without parameters)."""
    return tuple(tuple(activation_names(x)) for x in lists)


def _result_dtype(input_tensor_a, dtype):
    """The dtype the caller asks for with `dtype`, else the operands'. (The pack ring and the writer
    take their format from the output tensor, so a result dtype is no kernel change.)"""
    return dtype if dtype is not None else input_tensor_a.dtype


def _result_memory_config(input_tensor_a, input_tensor_b, memory_config, out_shape, core_set, row_major=False):
    """Where `memory_config` says, whatever the operands' placement. Else where the first
    operand is, but like the second where it is sharded and the first is interleaved in DRAM, or where both are
    sharded and the second's shard grid has more cores; a sharded placement keeps its layout, cores and
    orientation, with its shard shape scaled to the result's shape where that operand is the smaller one. The
    writer reaches `out` through its own TensorAccessor (or, sharded like the operands, packs into it in place),
    so a result placed apart from the operands needs no other program. `row_major`: the result is row-major,
    and its shards are counted in rows and elements."""
    if memory_config is not None:
        if not _unsized(memory_config):
            return memory_config
        # A sharded config without a shard spec: sharded like the first operand where it is sharded,
        # else like the second where it is, else in the layout the config names with a shard spec of whole tiles.
        for operand in (input_tensor_a, input_tensor_b):
            if not is_number(operand) and operand.memory_config().is_sharded():
                return _scaled_placement(operand, out_shape, core_set, row_major)
        return _op_sized_placement(memory_config, out_shape, core_set, row_major)
    like = input_tensor_a
    if not is_number(input_tensor_b) and input_tensor_b.memory_config().is_sharded():
        a_mc = input_tensor_a.memory_config()
        if not a_mc.is_sharded():
            if a_mc.buffer_type == ttnn.BufferType.DRAM:
                like = input_tensor_b
        elif input_tensor_b.memory_config().shard_spec.num_cores() > a_mc.shard_spec.num_cores():
            like = input_tensor_b
    return _scaled_placement(like, out_shape, core_set, row_major)


def _unsized(memory_config):
    """A sharded memory config without a shard spec (ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG and its siblings)."""
    return (
        memory_config.is_sharded()
        and memory_config.shard_spec is None
        and getattr(memory_config, "nd_shard_spec", None) is None
    )


def _row_major_view(shape):
    """(rows, elements per row) of a row-major tensor: every dim but the last flattened (no tile padding)."""
    shape = tuple(shape)
    return math.prod(shape[:-1]), shape[-1]


def _op_sized_placement(memory_config, out_shape, core_set, row_major=False):
    """`memory_config` without a shard spec beside two interleaved operands: its layout and buffer with a shard spec
    the op makes, every shard whole tiles, row-major orientation. The result's 2D tile view is dealt over the clusters
    of `core_set`: height shards of whole tile-rows over up to all of them, width shards of whole
    tile-columns likewise, block shards over the largest grid of the core set's first rectangle that the tile view
    fills (columns of tiles over x, rows over y). Each split uses the fewest clusters that give its largest shard,
    so no cluster is left without a shard. A row-major result (`row_major`) is dealt the same way in rows
    (whole rows, its own count: no tile padding) and in columns of whole tiles (32 elements)."""
    rows_t, cols_t = tile_view(out_shape)
    layout = memory_config.memory_layout
    L = ttnn.TensorMemoryLayout

    def split(units, cores):  # (units per shard, shards)
        per = max(1, math.ceil(units / max(1, min(units, cores))))
        return per, math.ceil(units / per)

    if row_major:
        rows_e, cols_e = _row_major_view(out_shape)
        if layout == L.BLOCK_SHARDED:
            box = core_set.ranges()[0]
            per_x, gx = split(cols_t, box.end.x - box.start.x + 1)
            per_y, gy = split(rows_e, box.end.y - box.start.y + 1)
            grid = ttnn.CoreRangeSet(
                [ttnn.CoreRange(box.start, ttnn.CoreCoord(box.start.x + gx - 1, box.start.y + gy - 1))]
            )
            shard = [per_y, min(per_x * TILE_HW, cols_e)]
        elif layout == L.HEIGHT_SHARDED:
            per, n = split(rows_e, core_set.num_cores())
            grid, shard = first_cores(core_set, n), [per, cols_e]
        else:
            per, n = split(cols_t, core_set.num_cores())
            grid, shard = first_cores(core_set, n), [rows_e, min(per * TILE_HW, cols_e)]
        return ttnn.MemoryConfig(
            layout, memory_config.buffer_type, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR)
        )

    if layout == L.BLOCK_SHARDED:
        box = core_set.ranges()[0]
        per_x, gx = split(cols_t, box.end.x - box.start.x + 1)
        per_y, gy = split(rows_t, box.end.y - box.start.y + 1)
        grid = ttnn.CoreRangeSet(
            [ttnn.CoreRange(box.start, ttnn.CoreCoord(box.start.x + gx - 1, box.start.y + gy - 1))]
        )
        shard = [per_y * TILE_HW, per_x * TILE_HW]
    else:
        height = layout == L.HEIGHT_SHARDED
        per, n = split(rows_t if height else cols_t, core_set.num_cores())
        grid = first_cores(core_set, n)
        shard = [per * TILE_HW, cols_t * TILE_HW] if height else [rows_t * TILE_HW, per * TILE_HW]
    return ttnn.MemoryConfig(
        layout, memory_config.buffer_type, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _scaled_placement(tensor, out_shape, core_set, row_major=False):
    """`tensor`'s memory config for a result of `out_shape`: as it is when interleaved or of the result's tile
    grid; else its shard shape scaled by the ratio of the result's 2D tile view to the tensor's. A sharded
    row-major operand's shard need not hold whole tiles: the result, in tile layout, is sharded the same way
    (its layout and buffer) with a shard spec of whole tiles the op makes (_op_sized_placement). A
    row-major result of two row-major operands (`row_major`) is scaled in rows and elements
    (_row_major_view), and sharded with a spec the op makes where the ratio is not whole."""
    mc = tensor.memory_config()
    if row_major and mc.is_sharded():
        rows, cols = _row_major_view(tensor.shape)
        out_rows, out_cols = _row_major_view(out_shape)
        if (rows, cols) == (out_rows, out_cols):
            return mc
        spec = mc.shard_spec
        if out_rows % rows or out_cols % cols:
            return _op_sized_placement(mc, out_shape, core_set, row_major)
        shard = [spec.shape[0] * (out_rows // rows), spec.shape[1] * (out_cols // cols)]
        return ttnn.MemoryConfig(mc.memory_layout, mc.buffer_type, ttnn.ShardSpec(spec.grid, shard, spec.orientation))
    if mc.is_sharded() and tensor.layout != ttnn.TILE_LAYOUT:
        return _op_sized_placement(mc, out_shape, core_set)
    rows, cols = tile_view(tensor.shape)
    out_rows, out_cols = tile_view(out_shape)
    if not mc.is_sharded() or (rows, cols) == (out_rows, out_cols):
        return mc
    spec = mc.shard_spec
    if out_rows % rows or out_cols % cols:
        raise NotImplementedError(
            f"add: the shard shape {list(spec.shape)} of a {list(tensor.shape)} operand does not scale to the "
            f"result's shape {list(out_shape)}"
        )
    shard = [spec.shape[0] * (out_rows // rows), spec.shape[1] * (out_cols // cols)]
    return ttnn.MemoryConfig(mc.memory_layout, mc.buffer_type, ttnn.ShardSpec(spec.grid, shard, spec.orientation))


def _dispatch(a, b, out, config, core_set, **knobs):
    """One generic_op of the call's program into `out`. `knobs`: the keyword knobs of create_program_artifacts
    (regime, from select_regime() on the public path, else from the operands' shapes; activations, the three lists of
    names; tests and measurements
    only: threads, ring_depth_per_neo, sync_tiles, max_block_tiles, chunk_tiles, b_resident_slices). The
    tensor indices say which of [a, b] each kernel tensor parameter is (the row broadcast swaps them when a is
    the row operand; a number b is no tensor: [a, out])."""
    spec, run_args, tensor_indices = create_program_artifacts(a, b, out, config, core_set=core_set, **knobs)
    io = [a, out] if is_number(b) else [a, b, out]
    return _generic_op(io, spec, run_args, tensor_indices)
