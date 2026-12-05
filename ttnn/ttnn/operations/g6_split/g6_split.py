# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_split — torch.split(x, split_size, dim) with an integer split_size.

One device program reads every tile page of x once and writes it once into the
piece it belongs to; returns the K new DRAM-interleaved pieces as a list.
"""

from __future__ import annotations

import math

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_split_program_descriptor import (
    BLOCK_TILES,
    effective_cb_depth_blocks,
    L1_BUDGET_BYTES,
    MAX_PIECES,
    build_program,
    geometry,
    l1_footprint_bytes,
    plan_work,
)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs = (scenario,), scenario = {"shape", "split_size", "dim"}."""
    scenario = inputs[0]
    shape = list(scenario["shape"])
    s = scenario["split_size"]
    d = scenario["dim"] % len(shape)
    n2, n3 = shape[-2], shape[-1]
    if n3 % 32 or (d == len(shape) - 1 and s % 32):
        return "w_non_aligned"
    if n2 % 32 or (d == len(shape) - 2 and s % 32):
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def validate(input_tensor, split_size, dim=0):
    # Structural ValueErrors first: the tagger needs a rank-4 shape and an int split_size.
    if not _is_int(split_size) or split_size < 1:
        raise ValueError(f"g6_split: split_size must be an int >= 1, got {split_size!r}")
    if not _is_int(dim) or not (-4 <= dim <= 3):
        raise ValueError(f"g6_split: dim must be an int in [-4, 3], got {dim!r}")
    shape = list(input_tensor.shape)
    if len(shape) != 4:
        raise ValueError(f"g6_split: input must be rank 4, got shape {shape}")
    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise ValueError("g6_split: input must be on device")
    mc = input_tensor.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"g6_split: input must be DRAM interleaved, got {mc}")
    if any(v == 0 for v in shape):
        raise ValueError(f"g6_split: zero-size dim in {shape}")
    d = dim % 4
    K = max(math.ceil(shape[d] / split_size), 1)
    if K > MAX_PIECES:
        raise ValueError(f"g6_split: K={K} pieces exceeds MAX_PIECES={MAX_PIECES}")

    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    scenario = {"shape": shape, "split_size": split_size, "dim": dim}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_split: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_split: unsupported combination (refinement candidate): {exc}")

    # L1 footprint (BB-05). block_tiles <= BLOCK_TILES, so the knob ceiling bounds every
    # shape; checking the bound avoids re-running split_work_to_cores on every call.
    footprint = l1_footprint_bytes(BLOCK_TILES, effective_cb_depth_blocks(), input_tensor.buffer_page_size())
    if footprint > L1_BUDGET_BYTES:
        raise ValueError(f"g6_split: L1 footprint {footprint} B exceeds {L1_BUDGET_BYTES} B")


# ---------------------------------------------------------------------------
# Plan report (BB-08)
# ---------------------------------------------------------------------------


def plan(x_shape, split_size, dim, device):
    d = dim % 4
    geo = geometry(x_shape, split_size, d)
    work = plan_work(geo["P"], device.compute_with_storage_grid_size())
    return {
        "num_cores": work["num_cores"],
        "pages_per_core_max": work["max_pages_per_core"],
        "block_tiles": work["block_tiles"],
        "K": geo["K"],
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_PROGRAM_CACHE = {}


def g6_split(input_tensor: ttnn.Tensor, split_size: int, dim: int = 0) -> list:
    validate(input_tensor, split_size, dim)

    d = dim % 4
    device = input_tensor.device()
    shape = [int(v) for v in input_tensor.shape]
    N_d = shape[d]
    K = max(math.ceil(N_d / split_size), 1)
    mem_cfg = input_tensor.memory_config()

    pieces = []
    for k in range(K):
        L_k = split_size if k < K - 1 else N_d - (K - 1) * split_size
        piece_shape = list(shape)
        piece_shape[d] = L_k
        pieces.append(
            ttnn.allocate_tensor_on_device(
                ttnn.Shape(piece_shape),
                input_tensor.dtype,
                input_tensor.layout,
                device,
                mem_cfg,
            )
        )

    key = (tuple(shape), input_tensor.dtype, input_tensor.layout, str(mem_cfg), split_size, d, id(device))
    program = _PROGRAM_CACHE.get(key)
    if program is None:
        program = build_program(input_tensor, pieces, split_size, d)
        _PROGRAM_CACHE[key] = program

    # One dispatch; generic_op's return (the last io tensor) is ignored.
    ttnn.generic_op([input_tensor, *pieces], program.descriptor(input_tensor, pieces))
    return pieces
