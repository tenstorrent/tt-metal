# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_chunk — torch.chunk(x, chunks, dim) as one device program.

P >= 2: one program reads every tile page of x once and writes it once into the piece
(and page) it belongs to; returns the P new pieces as a list.
P == 1: returns [input_tensor] itself — no program, no allocation.
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_chunk_program_descriptor import (
    BLOCK_TILES,
    CB_DEPTH_BLOCKS,
    L1_BUDGET_BYTES,
    MAX_PIECES,
    build_program,
    canonical_dim,
    geometry,
    l1_footprint_bytes,
    plan_work,
    split_params,
)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs = (scenario,), scenario in the form of
#    eval/golden_tests/g6_chunk/axes.py:scenario_of
#    {"shape", "dtype", "layout", "memory", "chunks", "dim"}
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    name = str(inputs[0]["dtype"]).lower()
    return getattr(ttnn, name, name)


def tag_layout(inputs, axes):
    name = str(inputs[0]["layout"]).upper()
    if name.startswith("TILE"):
        return ttnn.TILE_LAYOUT
    if name.startswith("ROW_MAJOR"):
        return ttnn.ROW_MAJOR_LAYOUT
    return name


def tag_memory_config(inputs, axes):
    mem = str(inputs[0]["memory"]).upper()
    if mem == "DRAM/INTERLEAVED":
        return "dram_interleaved"
    return mem.lower()


def tag_alignment(inputs, axes):
    scenario = inputs[0]
    shape = list(scenario["shape"])
    r = len(shape)
    d = scenario["dim"] % r
    S, P, _ = split_params(shape[d], scenario["chunks"])
    if P == 1 or d < r - 2 or S % 32 == 0:
        return "tile_aligned"
    return "w_non_aligned" if d == r - 1 else "h_non_aligned"


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "memory_config": tag_memory_config,
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "memory_config": ["dram_interleaved"],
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


def _name(value):
    name = getattr(value, "name", None) or str(value).split(".")[-1]
    return str(name)


def _scenario(input_tensor, chunks, dim):
    mc = input_tensor.memory_config()
    layout = _name(input_tensor.layout)
    return {
        "shape": [int(v) for v in input_tensor.shape],
        "dtype": _name(input_tensor.dtype).lower(),
        "layout": "TILE" if layout.startswith("TILE") else layout,
        "memory": f"{_name(mc.buffer_type)}/{_name(mc.memory_layout)}",
        "chunks": chunks,
        "dim": dim,
    }


def validate(input_tensor, chunks, dim=0):
    # 1-5: structural checks (ValueError), in the design's order.
    shape = [int(v) for v in input_tensor.shape]
    r = len(shape)
    if not (2 <= r <= 4):
        raise ValueError(f"g6_chunk: rank must be 2..4, got shape {shape}")
    if not _is_int(chunks) or chunks < 1:
        raise ValueError(f"g6_chunk: chunks must be an int >= 1, got {chunks!r}")
    if not _is_int(dim) or not (-r <= dim <= r - 1):
        raise ValueError(f"g6_chunk: dim must be an int in [{-r}, {r - 1}], got {dim!r}")
    if any(v == 0 for v in shape):
        raise ValueError(f"g6_chunk: zero-size dim in {shape}")
    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise ValueError("g6_chunk: input must be on device")

    # Registry gate.
    d = canonical_dim(dim, r)
    scenario = _scenario(input_tensor, chunks, d)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_chunk: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_chunk: unsupported combination (refinement candidate): {exc}")

    # Mechanism caps.
    _, P, _ = split_params(shape[d], chunks)
    if P > MAX_PIECES:
        raise ValueError(f"g6_chunk: P={P} pieces exceeds MAX_PIECES={MAX_PIECES}")
    # BB-05: block_tiles <= BLOCK_TILES, so the knob ceiling bounds every shape.
    footprint = l1_footprint_bytes(BLOCK_TILES, CB_DEPTH_BLOCKS, input_tensor.buffer_page_size())
    if footprint > L1_BUDGET_BYTES:
        raise ValueError(f"g6_chunk: L1 footprint {footprint} B exceeds {L1_BUDGET_BYTES} B")


# ---------------------------------------------------------------------------
# Plan report (BB-08)
# ---------------------------------------------------------------------------


def g6_chunk_plan(x_shape, chunks, dim, device):
    r = len(x_shape)
    d = canonical_dim(dim, r)
    geo = geometry(x_shape, chunks, d)
    if geo["P"] == 1:
        return {"regime": "identity", "num_cores": 0, "core_pages_max": 0, "block_tiles": 0, "P": 1}
    work = plan_work(geo["total_pages"], device.compute_with_storage_grid_size())
    return {
        "regime": "staged_copy",
        "num_cores": work["num_cores"],
        "core_pages_max": work["core_pages_max"],
        "block_tiles": work["block_tiles"],
        "P": geo["P"],
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_PROGRAM_CACHE = {}


def g6_chunk(input_tensor: ttnn.Tensor, chunks: int, dim: int = 0) -> list:
    validate(input_tensor, chunks, dim)

    shape = [int(v) for v in input_tensor.shape]
    d = canonical_dim(dim, len(shape))
    S, P, L_last = split_params(shape[d], chunks)
    if P == 1:
        return [input_tensor]

    device = input_tensor.device()
    mem_cfg = input_tensor.memory_config()
    pieces = []
    for k in range(P):
        piece_shape = list(shape)
        piece_shape[d] = S if k < P - 1 else L_last
        pieces.append(
            ttnn.allocate_tensor_on_device(
                ttnn.Shape(piece_shape), input_tensor.dtype, input_tensor.layout, device, mem_cfg
            )
        )

    key = (tuple(shape), input_tensor.dtype, input_tensor.layout, str(mem_cfg), S, d, P, device.id())
    program = _PROGRAM_CACHE.get(key)
    if program is None:
        program = build_program(input_tensor, pieces, chunks, d)
        _PROGRAM_CACHE[key] = program

    # One dispatch; generic_op's return value (the last io tensor) is not the result.
    ttnn.generic_op([input_tensor, *pieces], program.descriptor(input_tensor, pieces))
    return pieces
