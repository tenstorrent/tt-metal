# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""fold: space to depth of N images into channels-last rows, [N, H', W', C'].

The images are brought to channels last, zero-padded, cut into blocks of stride_h x stride_w positions, and each
block is laid out along the channels: block row, then block column, then channel. The elements are only moved.

A call dispatches exactly one Metal 2.0 ProgramSpec (fold_program_artifacts.py) with ttnn.generic_op, of the regime
regimes.pick names: a channels-first input is regrouped by tile transposes on the compute engines, a channels-last
one by data movement, or by DRAM bank runs and the engines. The op calls no other ttnn operation, and the result is
the only tensor the call allocates.

Host program: fold_program_artifacts.py. Kernels: kernels/.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations._op_placement import memory_axes

from . import regimes
from .axes import AXES, folded_shape, memory_word, padding6
from .fold_program_artifacts import DEST_TILES_FULL_SYNC_16B, NOC_MAX_BURST_BYTES, create_program_artifacts


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io (tensor_indices: name ->
    index in io)."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS: the properties of a call derived from its arguments (axes.py).
# ---------------------------------------------------------------------------

INPUT_TAGGERS = AXES


# ---------------------------------------------------------------------------
# 2. SUPPORTED: the values of each property of a call that the op accepts. They cover the two forms of ResNet-50's
#    call: a bfloat16 row-major tensor, channels first and height-sharded in L1 with the result into a
#    height-sharded config (the model's call), or channels last and interleaved in DRAM with the result in DRAM
#    (the call of the model's port to Quasar); padded symmetrically or not at all; the result not collapsed.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.ROW_MAJOR_LAYOUT],
    "memory_config": ["L1", "DRAM"],
    "sharding": ["height", "interleaved"],
    "input_form": ["nchw", "nhwc"],
    "pad": ["none", "symmetric"],
    "output_memory": ["L1/height", "DRAM"],
    "form": ["folded"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses. None.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------


def _reject_malformed(
    input_tensor, stride_h, stride_w, use_transpose_as_fold, padding, override_memory_config, collapse_output
):
    """The malformed calls, each with its error, before any property of the call is read."""
    if not isinstance(input_tensor, ttnn.Tensor):
        raise TypeError(f"fold: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("fold: the input tensor is not on a device")
    if len(input_tensor.shape) != 4:
        raise ValueError(
            f"fold: the input must be of rank 4 (N images of H x W positions with C channels), "
            f"got shape {list(input_tensor.shape)}"
        )
    for name, s in (("stride_h", stride_h), ("stride_w", stride_w)):
        if isinstance(s, bool) or not isinstance(s, int) or s < 1:
            raise ValueError(f"fold: {name} must be an int of 1 or more, got {s!r}")
    top, bottom, left, right, _, _ = padding6(padding)  # not 2, 4 or 6 ints of 0 or more: ValueError
    shape = tuple(input_tensor.shape)
    h, w = (shape[2], shape[3]) if use_transpose_as_fold else (shape[1], shape[2])
    if (h + top + bottom) % stride_h or (w + left + right) % stride_w:  # a block would be cut
        raise ValueError(
            f"fold: the padded image {h + top + bottom} x {w + left + right} is not a whole number of "
            f"{stride_h} x {stride_w} blocks"
        )
    if collapse_output and use_transpose_as_fold:
        raise ValueError("fold: collapse_output=True with use_transpose_as_fold=True is refused (as tt-metal's op)")
    memory_word(override_memory_config)  # a memory config or None, else TypeError


def _entry(input_tensor, stride_h, stride_w, use_transpose_as_fold, padding, override_memory_config, collapse_output):
    """The call as the tuple the property functions of axes.py read (axes.ENTRY's order)."""
    return (
        tuple(input_tensor.shape),
        stride_h,
        stride_w,
        use_transpose_as_fold,
        padding,
        override_memory_config,
        collapse_output,
    )


def _axes(entry, input_tensor):
    placed = memory_axes(input_tensor)
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "memory_config": placed["memory_config"],
        "sharding": placed["sharding"],
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(entry, axes)
    return axes


def _check_caps(input_tensor, stride_h, stride_w, use_transpose_as_fold, padding):
    """The limits of the regime the call takes: NotImplementedError naming the limit."""
    *_, front, back = padding6(padding)
    elem = input_tensor.element_size()
    if not use_transpose_as_fold:  # ChannelsLastRuns: an entry holds at least one result row
        n, h, w, c = input_tensor.shape
        row = stride_h * stride_w * (c + front + back) * elem
        if row > NOC_MAX_BURST_BYTES:
            raise NotImplementedError(
                f"fold: a result row of {row} B is larger than one NoC transfer ({NOC_MAX_BURST_BYTES} B)"
            )
        return
    if stride_w > regimes.MAX_STRIDE_W:
        raise NotImplementedError(
            f"fold: stride_w {stride_w} > {regimes.MAX_STRIDE_W} (one DEST section of "
            f"{DEST_TILES_FULL_SYNC_16B} tiles per X_c entry)"
        )
    if stride_h > regimes.MAX_STRIDE_H:
        raise NotImplementedError(
            f"fold: stride_h {stride_h} > {regimes.MAX_STRIDE_H} (one tile height of padded rows per stripe)"
        )
    n, c, h, w = input_tensor.shape
    align = ttnn.get_l1_alignment()
    if (w * elem) % align or (stride_h * stride_w * (c + front + back) * elem) % align:
        raise NotImplementedError(
            f"fold: an input row ({w * elem} B) or a result row "
            f"({stride_h * stride_w * (c + front + back) * elem} B) is not a multiple of the L1 "
            f"alignment ({align} B)"
        )


def _check_result_config(config, shape):
    """A height-sharded config must hold the result: shards C' elements wide and enough rows in all."""
    if config is None or config.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        return
    rows, width = math.prod(shape[:-1]), shape[-1]
    shard_rows, shard_width = config.shard_spec.shape
    cores = config.shard_spec.grid.num_cores()
    if shard_width != width:
        raise ValueError(f"fold: the result's shards are {shard_width} elements wide; its rows are {width}")
    if shard_rows * cores < rows:
        raise ValueError(f"fold: {cores} shards of {shard_rows} rows cannot hold the result's {rows} rows")


def validate(
    input_tensor,
    stride_h,
    stride_w,
    use_transpose_as_fold=False,
    padding=(0, 0),
    override_memory_config=None,
    collapse_output=False,
):
    """Refuse a malformed call (ValueError, TypeError), anything outside SUPPORTED or inside EXCLUSIONS, and a call
    past a limit of its regime (NotImplementedError). Returns the call's properties."""
    _reject_malformed(
        input_tensor, stride_h, stride_w, use_transpose_as_fold, padding, override_memory_config, collapse_output
    )
    entry = _entry(
        input_tensor, stride_h, stride_w, use_transpose_as_fold, padding, override_memory_config, collapse_output
    )
    axes = _axes(entry, input_tensor)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"fold: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"fold: unsupported combination: {exc}")

    _check_caps(input_tensor, stride_h, stride_w, use_transpose_as_fold, padding)
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def fold(
    input_tensor: ttnn.Tensor,  # [N, H, W, C]; with use_transpose_as_fold=True, [N, C, H, W]
    stride_h: int,  # the height of a block
    stride_w: int,  # the width of a block
    use_transpose_as_fold: bool = False,  # True: the input is channels first, [N, C, H, W]
    padding=(0, 0),  # (pad_h, pad_w); (top, bottom, left, right); or (top, bottom, left, right, c_front, c_back)
    override_memory_config: "ttnn.MemoryConfig" = None,  # where the result goes; None: like the input
    collapse_output: bool = False,  # the result as [1, 1, N*H'*W', C']
) -> ttnn.Tensor:
    """N images folded into channels-last rows [N, H', W', C']: H' = padded H / stride_h, W' = padded W / stride_w,
    C' = stride_h * stride_w * padded C. Row-major, of the input's dtype, in `override_memory_config`."""
    validate(input_tensor, stride_h, stride_w, use_transpose_as_fold, padding, override_memory_config, collapse_output)

    shape = folded_shape(tuple(input_tensor.shape), stride_h, stride_w, use_transpose_as_fold, padding, collapse_output)
    _check_result_config(override_memory_config, shape)
    out_spec = ttnn.TensorSpec(ttnn.Shape(shape), input_tensor.dtype, ttnn.ROW_MAJOR_LAYOUT, override_memory_config)
    output = ttnn.allocate_tensor_on_device(out_spec, input_tensor.device())

    spec, run_args, tensor_indices = create_program_artifacts(
        input_tensor,
        output,
        stride_h,
        stride_w,
        use_transpose_as_fold,
        padding,
        override_memory_config,
        collapse_output,
    )
    return _generic_op([input_tensor, output], spec, run_args, tensor_indices)
