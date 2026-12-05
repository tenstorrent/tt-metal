# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_move — move an L1 BLOCK_SHARDED tensor into a freshly allocated tensor of the same spec.

Releases input_tensor's storage, allocates the output with the input's spec (the allocator may
place it over the released storage), and moves every shard's bytes inside its own core's L1 with
memmove semantics. d = dst - src == 0 -> no program. Exactly one generic_op dispatch otherwise.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import g6_move_program_descriptor as _pd
from .g6_move_program_descriptor import build_program

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — no shape-derived axis
# ---------------------------------------------------------------------------
INPUT_TAGGERS = {}

# ---------------------------------------------------------------------------
# 2. SUPPORTED (== feature_spec.TARGET)
# ---------------------------------------------------------------------------
SUPPORTED = {
    "dtype": [ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------
EXCLUSIONS = []

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},  # zero CBs
}


# ---------------------------------------------------------------------------
# 4. validate() — everything here runs before the release
# ---------------------------------------------------------------------------
def validate(input_tensor):
    if not isinstance(input_tensor, ttnn.Tensor):
        raise RuntimeError("g6_move: input_tensor must be a ttnn.Tensor")
    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise RuntimeError("g6_move: input_tensor must be on device")
    if not input_tensor.is_allocated():
        raise RuntimeError("g6_move: input_tensor is not allocated (already released)")

    mc = input_tensor.memory_config()
    if mc.buffer_type != ttnn.BufferType.L1:
        raise ValueError(f"g6_move: input must be in L1, got {mc.buffer_type}")
    if mc.memory_layout != ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        raise ValueError(f"g6_move: input must be BLOCK_SHARDED, got {mc.memory_layout}")
    if mc.shard_spec is None:
        raise ValueError("g6_move: input has no shard spec")

    shape = list(input_tensor.shape)
    if len(shape) != 4:
        raise ValueError(f"g6_move: input must be rank 4, got {shape}")
    n, c, h, w = shape
    if (n * c * h) % 32 != 0 or w % 32 != 0:
        raise ValueError(f"g6_move: 2-D view of {shape} must be tile aligned")
    sh, sw = mc.shard_spec.shape
    if sh % 32 != 0 or sw % 32 != 0:
        raise ValueError(f"g6_move: shard shape {(sh, sw)} must be multiples of 32")

    axes = {"dtype": input_tensor.dtype, "layout": input_tensor.layout}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((input_tensor.shape,), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_move: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_move: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Plan / role reporting
# ---------------------------------------------------------------------------
_LAST_PLAN = None


def last_plan():
    """{"plan": "no_program"|"one_program", "d": int, "regime": ...} of the latest call."""
    return _LAST_PLAN


def core_roles(input_tensor):
    grid = input_tensor.memory_config().shard_spec.grid
    roles = {}
    for cr in grid.ranges():
        for y in range(cr.start.y, cr.end.y + 1):
            for x in range(cr.start.x, cr.end.x + 1):
                roles[(x, y)] = "shard_mover"
    return roles


# Python-side descriptor cache keyed by the spec; only the two common RT values change per call.
_PROGRAM_CACHE = {}


def _cache_key(input_tensor):
    return (
        tuple(input_tensor.shape),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        input_tensor.buffer_page_size(),
        _pd.MAX_CHUNK_BYTES,  # block-extent knob: a CT arg, so it must key the Python cache too
        _pd.INFLIGHT_DEPTH,  # hazard-chain depth knob: a CT arg too
        _pd.NUM_MOVERS,  # mover-count knob: kernel count + CT arg
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def g6_move(input_tensor: ttnn.Tensor) -> ttnn.Tensor:
    global _LAST_PLAN
    validate(input_tensor)

    # Snapshot (before the release; nothing is allocated here).
    device = input_tensor.device()
    spec = input_tensor.spec
    src_addr = input_tensor.buffer_address()
    key = _cache_key(input_tensor)
    program = _PROGRAM_CACHE.get(key)
    if program is None:
        program = build_program(input_tensor)
        _PROGRAM_CACHE[key] = program
    shard_bytes = program.shard_bytes

    # Release, then allocate immediately (nothing in between).
    ttnn.deallocate(input_tensor, force=True)
    if input_tensor.is_allocated():
        raise RuntimeError("g6_move: input_tensor storage could not be released")
    out = ttnn.allocate_tensor_on_device(spec, device)

    dst_addr = out.buffer_address()
    d = dst_addr - src_addr
    if d == 0:
        _LAST_PLAN = {"plan": "no_program", "d": 0, "regime": None}
        return out

    if abs(d) >= shard_bytes:
        regime = "disjoint"
    else:
        regime = "ordered_up" if d > 0 else "ordered_down"
    _LAST_PLAN = {"plan": "one_program", "d": d, "regime": regime}
    return ttnn.generic_op([out], program.descriptor(src_addr, dst_addr))
