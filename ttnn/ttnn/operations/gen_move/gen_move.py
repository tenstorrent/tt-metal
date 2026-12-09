# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_move — ttnn.move, answered by the op's own device programs.

gen_move(input_tensor, *, memory_config=None) releases input_tensor's storage, allocates the output
(the input's spec, or the input's shape/dtype/layout/tile in `memory_config`), and moves the bytes:

* same spec, d = dst - src == 0, or an empty buffer -> no program (the output is the storage);
* same spec in L1 (interleaved or any sharding) -> each L1 bank core memmoves its own region with
  self-aimed NoC reads (`l1_self`, the Phase 0 kernel);
* same spec in DRAM -> each DRAM bank's region is memmoved through an L1 staging ring
  (`dram_stage`);
* another memory config -> page-by-page relayout (`relayout`), two-phase when the released
  source and the new storage can overlap.

Exactly one generic_op dispatch when bytes move; no native ttnn op.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import gen_move_program_descriptor as _pd

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — no shape-derived axis
# ---------------------------------------------------------------------------
INPUT_TAGGERS = {}

# ---------------------------------------------------------------------------
# 2. SUPPORTED (== feature_spec.TARGET)
# ---------------------------------------------------------------------------
SUPPORTED = {
    # Refinement 2: every dtype and layout ttnn.move takes (the move is a byte copy).
    "dtype": [
        ttnn.bfloat8_b,
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.bfloat4_b,
        ttnn.uint8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------
EXCLUSIONS = []

# ttnn.move raises for a DRAM-sharded move whose destination differs from the source; the op
# mirrors that error (contract: same error kind as stock). The dram_stage plan itself handles
# DRAM sharding (per-bank regions); True enables it.
DRAM_SHARDED_MOVES = False

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},  # zero CBs
}


# ---------------------------------------------------------------------------
# 4. validate() — everything here runs before the release
# ---------------------------------------------------------------------------
def _out_memory_config(input_tensor, memory_config):
    """ttnn.move's output memory config: the input's by default. A sharded input keeps its own
    shard spec and takes only the memory layout and buffer type of the requested config."""
    in_mc = input_tensor.memory_config()
    if memory_config is None:
        return in_mc
    if in_mc.is_sharded() and memory_config.is_sharded() and memory_config != in_mc:
        if in_mc.shard_spec is not None:
            return ttnn.MemoryConfig(memory_config.memory_layout, memory_config.buffer_type, in_mc.shard_spec)
        return ttnn.MemoryConfig(memory_config.buffer_type, in_mc.nd_shard_spec)
    return memory_config


def _same_placement(in_mc, out_mc):
    """Every byte stays at the same bank offset: same config, or the same shard spec in the same
    memory under another sharded layout name."""
    if out_mc == in_mc:
        return True
    return in_mc.is_sharded() and out_mc.is_sharded() and in_mc.buffer_type == out_mc.buffer_type


def validate(input_tensor, memory_config=None):
    # Same error kinds as ttnn.move: wrong argument types are TypeErrors (binding), the rest
    # RuntimeErrors (TT_FATAL).
    if not isinstance(input_tensor, ttnn.Tensor):
        raise TypeError(f"gen_move: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    if memory_config is not None and not isinstance(memory_config, ttnn.MemoryConfig):
        raise TypeError(
            f"gen_move: memory_config must be a ttnn.MemoryConfig or None, got {type(memory_config).__name__}"
        )
    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise RuntimeError("gen_move: Expected Tensor with DeviceStorage, got StorageType::HOST")
    if not input_tensor.is_allocated():
        raise RuntimeError("gen_move: input_tensor is not allocated (already released)")

    in_mc = input_tensor.memory_config()
    out_mc = _out_memory_config(input_tensor, memory_config)
    if not _same_placement(in_mc, out_mc):
        if in_mc.is_sharded() and not out_mc.is_sharded():
            raise RuntimeError("gen_move: Expected output tensor memory config to be sharded")
        if in_mc.is_sharded() and out_mc.buffer_type != in_mc.buffer_type:
            raise RuntimeError("gen_move: Expected input buffer alignment and output buffer alignment to be equal")
        out_page = _out_spec(input_tensor, out_mc).compute_page_size_bytes()
        if out_page != input_tensor.buffer_page_size():
            # ROW_MAJOR into width/block sharding: the page is cut. Stock refuses it from L1 (CB page
            # divisibility) and returns unrelated bytes from DRAM; the op refuses it either way.
            raise RuntimeError(
                f"gen_move: output page size {out_page} B must equal input page size {input_tensor.buffer_page_size()} B"
            )

    axes = {"dtype": input_tensor.dtype, "layout": input_tensor.layout}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((input_tensor.shape,), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_move: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_move: unsupported combination (refinement candidate): {exc}")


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


def _cache_key(input_tensor, plan="l1_self", extra=()):
    return (
        plan,
        tuple(input_tensor.shape),
        tuple(input_tensor.padded_shape),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.tile),
        str(input_tensor.memory_config()),
        input_tensor.buffer_page_size(),
        _pd.MAX_CHUNK_BYTES,  # block-extent knob: a CT arg, so it must key the Python cache too
        _pd.INFLIGHT_DEPTH,  # hazard-chain depth knob: a CT arg too
        _pd.NUM_MOVERS,  # mover-count knob: kernel count + CT arg
        _pd.dram_knobs(),
        _pd.relayout_knobs(),
        _pd.pull_knobs(),
    ) + tuple(extra)


def _cached(key, build):
    program = _PROGRAM_CACHE.get(key)
    if program is None:
        program = build()
        _PROGRAM_CACHE[key] = program
    return program


def _out_spec(input_tensor, out_mc):
    spec = input_tensor.spec
    if out_mc == input_tensor.memory_config():
        return spec
    return ttnn.TensorSpec(input_tensor.shape, input_tensor.dtype, input_tensor.layout, out_mc, tile=input_tensor.tile)


def _dispatch(out, topology, descriptor):
    # ttnn.move's output carries the input's tensor topology when a program produced it (a
    # program-free answer keeps the fresh allocation's topology, as stock does).
    out.update_tensor_topology(topology)
    return ttnn.generic_op([out], descriptor)


# ---------------------------------------------------------------------------
# Public entry point (ttnn.move's signature)
# ---------------------------------------------------------------------------
def gen_move(input_tensor: ttnn.Tensor, *, memory_config: ttnn.MemoryConfig | None = None) -> ttnn.Tensor:
    global _LAST_PLAN
    validate(input_tensor, memory_config)

    # Snapshot (before the release; nothing is allocated here).
    device = input_tensor.device()
    in_mc = input_tensor.memory_config()
    out_mc = _out_memory_config(input_tensor, memory_config)
    same = _same_placement(in_mc, out_mc)
    out_spec = _out_spec(input_tensor, out_mc)
    topology = input_tensor.tensor_topology()
    src_addr = input_tensor.buffer_address()
    empty = input_tensor.buffer_num_pages() == 0
    region = 0 if empty else _pd.region_bytes(input_tensor.spec, device)
    src_info = None
    if same:
        is_l1 = in_mc.buffer_type == ttnn.BufferType.L1
        plan = "l1_self" if is_l1 else "dram_stage"
        if not empty and region > 0:
            if is_l1:
                program = _cached(_cache_key(input_tensor, "l1_self"), lambda: _pd.build_l1_program(input_tensor))
                # the L1 staging alternative (chosen per call once d is known)
                stage_program = _cached(
                    _cache_key(input_tensor, "l1_stage"), lambda: _pd.build_stage_program(input_tensor)
                )
            else:
                program = _cached(_cache_key(input_tensor, plan), lambda: _pd.build_stage_program(input_tensor))
    else:
        plan = "relayout"
        if not empty:
            src_info = _pd.relayout_source_info(input_tensor)
            relayout_key = _cache_key(input_tensor, plan, (str(out_mc),))

    # Release, then allocate immediately (nothing in between).
    ttnn.deallocate(input_tensor, force=True)
    if input_tensor.is_allocated():
        raise RuntimeError("gen_move: input_tensor storage could not be released")
    out = ttnn.allocate_tensor_on_device(out_spec, device)

    if empty or (same and region == 0):
        _LAST_PLAN = {"plan": "no_program", "d": 0, "regime": None}
        return out

    dst_addr = out.buffer_address()
    d = dst_addr - src_addr
    if same:
        if d == 0:
            _LAST_PLAN = {"plan": "no_program", "d": 0, "regime": None}
            return out
        if out_mc.buffer_type == ttnn.BufferType.DRAM and out_mc.is_sharded() and not DRAM_SHARDED_MOVES:
            # Stock refuses a DRAM-sharded move that has to copy (after the release, as here).
            ttnn.deallocate(out)
            raise RuntimeError("gen_move: Only L1 buffers can have an associated circular buffer!")
        if (
            is_l1
            and _pd.l1_stage_wins(region, d)
            and _pd.l1_cb_base(device) + stage_program.cb_bytes <= min(src_addr, dst_addr)
        ):
            # long self-move chain: stage through an L1 ring that lies below both buffers
            plan, program = "l1_stage", stage_program
        if abs(d) >= region:
            regime = "disjoint"
        else:
            regime = "ordered_up" if d > 0 else "ordered_down"
        _LAST_PLAN = {"plan": "one_program", "kind": plan, "d": d, "regime": regime}
        return _dispatch(out, topology, program.descriptor(src_addr, dst_addr))

    # relayout: the released source and the new storage can only overlap in the same memory
    in_bt, out_bt = in_mc.buffer_type, out_mc.buffer_type
    overlap = False
    if in_bt == out_bt:
        out_region = _pd.region_bytes(out.spec, device)
        overlap = src_addr < dst_addr + out_region and dst_addr < src_addr + region
    mode = _pd.relayout_mode(src_info, overlap)
    if _pd.pull_wins(out_mc) and mode != _pd.RELAYOUT_TWO_PHASE:
        # into L1 shards on few cores: the shard cores pull their pages (stashing an overlapped
        # L1 source first) instead of every core pushing into the few shard cores
        stash = mode == _pd.RELAYOUT_STASH
        mode = "pull_stash" if stash else "pull"
        program = _cached(relayout_key + (mode,), lambda: _pd.build_pull_program(src_info, out, stash))
    else:
        program = _cached(relayout_key + (mode,), lambda: _pd.build_relayout_program(src_info, out, mode))
    if in_bt == ttnn.BufferType.L1 and _pd.l1_cb_base(device) + program.cb_bytes > src_addr:
        # the staging CB region (bottom of L1) would cover bytes of the released source
        raise RuntimeError(f"gen_move: staging {program.cb_bytes} B per core would cover the released L1 source")
    _LAST_PLAN = {
        "plan": "one_program",
        "kind": "relayout",
        "d": d,
        "regime": mode if isinstance(mode, str) else ("stream", "two_phase", "stash")[mode],
    }
    return _dispatch(out, topology, program.descriptor(src_addr, dst_addr))
