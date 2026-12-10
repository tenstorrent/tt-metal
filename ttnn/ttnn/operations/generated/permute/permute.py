# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""permute: the dimensions of a tensor reordered, as torch.permute does, as one Metal 2.0 ProgramSpec dispatch.

The op only moves data: every element arrives unchanged, in a new tensor of the input's dtype and layout,
allocated where the input is. A call dispatches exactly one ProgramSpec (permute_program_artifacts.py) with
ttnn.generic_op; which regime it is depends on the layout, on what `dims` does to the last two dimensions and
on where the input lies (regimes.py).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, SupportRefusal, UnsupportedAxisValue
from ttnn.operations._op_placement import memory_axes

from .axes import AXES
from .permute_program_artifacts import NOC_MAX_BURST_BYTES, canonical_dims, create_program_artifacts


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io (tensor_indices: name ->
    index in io)."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS: the properties of a call derived from its input's shape and from `dims` (axes.py).
# ---------------------------------------------------------------------------

INPUT_TAGGERS = AXES


# ---------------------------------------------------------------------------
# 2. SUPPORTED: the values of each property of a call that the op accepts. They cover what YOLOv8's calls need: a
#    bfloat16 tensor of rank 3 or 4, in row-major or tile layout, interleaved in DRAM or in L1, with any
#    permutation and any alignment to tiles.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "memory_config": ["DRAM", "L1"],
    "sharding": ["interleaved"],
    "permutation": ["leading", "last_two", "general"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "rank": [3, 4],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses. None.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------


def _axes(input_tensor, dims):
    """The properties of a call: the tensor's dtype and layout, where it lives (its buffer and how the buffer is
    laid out, so that a sharded input is refused by name), then every tagger on (shape, dims), once `dims` is known
    to be a permutation of the tensor's dimensions."""
    shape = tuple(input_tensor.shape)
    canonical_dims(shape, dims)  # refuses a malformed `dims`; the taggers read a negative entry as d + rank too
    placed = memory_axes(input_tensor)
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "memory_config": placed["memory_config"],
        "sharding": placed["sharding"],
    }
    entry = (shape, tuple(dims))
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(entry, axes)
    return axes


def validate(input_tensor, dims):
    """Refuse a malformed call (an input that is no tensor, a `dims` that is not a permutation of its dimensions)
    and anything outside SUPPORTED or inside EXCLUSIONS (NotImplementedError). Returns the call's properties."""
    if not isinstance(input_tensor, ttnn.Tensor):
        raise TypeError(f"permute: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    axes = _axes(input_tensor, dims)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"permute: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"permute: unsupported combination: {exc}")

    # A limit of the mechanism: one implicit-sync ring entry is one NoC packet. Only PageCopy
    # (row-major with W staying last) moves a whole row per entry; RowTranspose moves row chunks of at most one
    # stripe and row segments of one tile row, so the cap does not bind it.
    rank = len(input_tensor.shape)
    w_stays = canonical_dims(input_tensor.shape, dims)[-1] == rank - 1
    if (
        input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT
        and w_stays
        and input_tensor.buffer_page_size() > NOC_MAX_BURST_BYTES
    ):
        raise SupportRefusal(
            f"permute: a row of {input_tensor.buffer_page_size()} B exceeds one NoC packet ({NOC_MAX_BURST_BYTES} B)"
        )
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def permute(
    input_tensor: ttnn.Tensor,
    dims,  # list or tuple of ints, one per dimension: the new order
) -> ttnn.Tensor:
    validate(input_tensor, dims)

    shape = list(input_tensor.shape)
    canon = canonical_dims(shape, dims)
    # The output is allocated in the input's buffer (DRAM for a DRAM input, L1 for an L1 input), interleaved, as
    # ttnn.permute does when no memory config is given. In tile layout its tiles are padded for the new shape.
    out_memory = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, input_tensor.memory_config().buffer_type)
    out_spec = ttnn.TensorSpec(
        ttnn.Shape([shape[d] for d in canon]),
        input_tensor.dtype,
        input_tensor.layout,
        out_memory,
        tile=input_tensor.tile,
    )
    output = ttnn.allocate_tensor_on_device(out_spec, input_tensor.device())

    spec, run_args, tensor_indices = create_program_artifacts(input_tensor, output, canon)
    return _generic_op([input_tensor, output], spec, run_args, tensor_indices)
