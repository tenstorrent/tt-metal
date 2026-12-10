# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""argmax along the last dimension, as one Metal 2.0 ProgramSpec dispatch.

A compare-and-index scan on the data-movement harts: rows, or segments of rows, are dealt to every scanner
thread of the grid, and the segments of a row are merged by a gather inside the same program. The result is
torch.argmax's: the index of the largest element of each row, the lowest index where several are equally the
largest (+0.0 and -0.0 are equal), as a uint32 row-major tensor allocated where the input is.

Host program: argmax_program_artifacts.py. Kernel: kernels/argmax_scan.cpp.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations._op_placement import memory_axes

from .argmax_program_artifacts import create_program_artifacts
from .axes import AXES


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io (tensor_indices: name ->
    index in io)."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS: the properties of a call derived from its input's shape (axes.py).
# ---------------------------------------------------------------------------

INPUT_TAGGERS = AXES

# ---------------------------------------------------------------------------
# 2. SUPPORTED: the values of each property of a call that the op accepts. They are what Qwen3-VL's calls
#    need: a bfloat16 tensor of rank 4 in row-major layout, interleaved in DRAM, searched along its last
#    dimension, the dimension removed. `dim` is listed as a negative offset.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.ROW_MAJOR_LAYOUT],
    "memory_config": ["DRAM"],
    "sharding": ["interleaved"],
    "dim": [-1],
    "keepdim": [False],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "rank": [4],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses. None.
# ---------------------------------------------------------------------------

EXCLUSIONS = []

# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------

_UINT32_LIMIT = 2**32


def _canonical_dim(dim, ndim):
    """`dim` as a negative offset, Torch convention (rank-4 `dim=3` is `-1`); None stays None."""
    if dim is None:
        return None
    return dim if dim < 0 else dim - ndim


def validate(input_tensor, dim=None, keepdim=False, *, sub_core_grids=None, output_tensor=None):
    """Refuse a malformed call (`dim` outside the rank, an `output_tensor`) and anything outside SUPPORTED or
    inside EXCLUSIONS (NotImplementedError). Returns the call's properties.

    `sub_core_grids` is never read here: it says where the work runs, not what is computed.
    """
    # The op allocates its result; it writes into no tensor of the caller's.
    if output_tensor is not None:
        raise ValueError("argmax: output_tensor must be None; the op allocates its own output")

    shape = tuple(input_tensor.shape)
    ndim = len(shape)
    # dim outside the rank
    if dim is not None:
        if not isinstance(dim, int) or isinstance(dim, bool):
            raise TypeError(f"argmax: dim must be an int or None, got {type(dim).__name__}")
        if not (-ndim <= dim <= ndim - 1):
            raise IndexError(f"argmax: dim={dim} is out of range for a rank-{ndim} tensor [{-ndim}, {ndim - 1}]")

    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        **memory_axes(input_tensor),  # memory_config and sharding
        "dim": _canonical_dim(dim, ndim),  # canonicalised before the support check, so a positive alias passes
        "keepdim": bool(keepdim),
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((shape,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"argmax: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"argmax: unsupported combination: {exc}")

    # Limits of the implementation: an index and a row count are carried as uint32.
    rows = math.prod(shape[:-1])
    if shape[-1] >= _UINT32_LIMIT or rows >= _UINT32_LIMIT:
        raise NotImplementedError("argmax: a row count or a row length of 2**32 or more does not fit a uint32 index")
    if shape[-1] == 0 or rows == 0:
        raise NotImplementedError("argmax: an empty input has no maximum")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _output_shape(shape, keepdim):
    """The input's shape with the last dimension removed, or kept with size 1."""
    return list(shape[:-1]) + [1] if keepdim else list(shape[:-1])


def argmax(
    input_tensor: ttnn.Tensor,
    dim: int = None,
    keepdim: bool = False,
    *,
    sub_core_grids: "ttnn.CoreRangeSet" = None,
    output_tensor: ttnn.Tensor = None,
) -> ttnn.Tensor:
    """Index of the largest element along `dim` (lowest index on ties, +0.0 == -0.0), as uint32 row-major."""
    return _argmax(input_tensor, dim, keepdim, sub_core_grids=sub_core_grids, output_tensor=output_tensor)


def _argmax(input_tensor, dim=None, keepdim=False, *, sub_core_grids=None, output_tensor=None, **probes):
    """The entry point with the test probes of create_program_artifacts (`probe_scanner_ids`)."""
    validate(input_tensor, dim, keepdim, sub_core_grids=sub_core_grids, output_tensor=output_tensor)

    device = input_tensor.device()
    out_shape = _output_shape(tuple(input_tensor.shape), keepdim)
    # The output lives where the input does, interleaved.
    out_spec = ttnn.TensorSpec(
        ttnn.Shape(out_shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, memory_config=input_tensor.memory_config()
    )
    output = ttnn.allocate_tensor_on_device(out_spec, device)

    spec, run_args, tensor_indices = create_program_artifacts(
        input_tensor, output, sub_core_grids=sub_core_grids, **probes
    )
    return _generic_op([input_tensor, output], spec, run_args, tensor_indices)
