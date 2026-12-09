# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_move — ttnn.move, answered by the op's own device programs.

gen_move(input_tensor, *, memory_config=None) releases input_tensor's storage, allocates the output
(the input's spec, or the input's shape/dtype/layout/tile in `memory_config`), and moves the bytes:

* same spec, d = dst - src == 0, or an empty buffer -> no program (the output is the storage);
* same spec in L1 (interleaved or any sharding) -> each L1 bank core memmoves its own region with
  self-aimed NoC writes (`l1_self`, the Phase 0 kernel; writes since Perf 1);
* same spec in DRAM -> each DRAM bank's region is memmoved through an L1 staging ring
  (`dram_stage`);
* another memory config -> page-by-page relayout (`relayout`), two-phase when the released
  source and the new storage can overlap.

Exactly one generic_op dispatch when bytes move; no native ttnn op.
"""

from __future__ import annotations

import operator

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


# Python-side program cache keyed by the spec (built on a miss only); only the two common RT values
# change per call.
_PROGRAM_CACHE = {}


# Every module knob a cached program depends on (tests and sweeps mutate them); read with one C call
# per lookup (operator.attrgetter), so a mutated knob gets its own cache entry.
_knobs = operator.attrgetter(
    "MAX_CHUNK_BYTES",  # block-extent knob: a CT arg
    "NUM_MOVERS",  # mover-count knob: kernel count + CT arg
    "PROFILE_ZONES",
    "STAGE_SLOT_BYTES",
    "RESIDUE_CHUNK_BYTES",
    "STAGE_DEPTH",
    "STAGE_READ_BATCH",
    "MIN_SEG_BYTES",
    "MOVERS_PER_BANK_MAX",
    "STAGE_MIN_CHAIN",
    "DRAM_LOCAL_CORES",
    "RELAYOUT_BLOCK_PAGES",
    "RELAYOUT_DEPTH",
    "RELAYOUT_STRIDED",
    "PULL_BARRIER_PAGES",
    "PULL_MAX_SHARD_CORES",
)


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
        _knobs(_pd),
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


# ---------------------------------------------------------------------------
# Host fast path (Perf 1): one lookup per call
# ---------------------------------------------------------------------------
# memory_config -> [_Entry, ...], most recently used first. The key hashes by value (None or a
# MemoryConfig); ttnn's TensorSpec / Shape / Tile hash by object id, so the entries
# under one key are told apart by full TensorSpec equality (one C++ compare). An entry exists only for
# a (spec, memory_config) pair that passed validate(), and holds everything the call needs: out spec,
# region, plan, the program(s). The dynamic checks (type, device storage, allocated) run on every call.
_FAST = {}


class _KnobWatch(type(_pd)):
    """The program-descriptor module's class: setting (or deleting) any of its attributes, which is
    how tests and sweeps change a knob, empties _FAST, so a hit never reads the knobs."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        _FAST.clear()

    def __delattr__(self, name):
        super().__delattr__(name)
        _FAST.clear()


_pd.__class__ = _KnobWatch


# Registry watch (Perf 3): the registry (SUPPORTED, EXCLUSIONS, INPUT_TAGGERS) is held in watched
# containers, and every way a test changes it — mutating a list or dict in place, assigning an item,
# rebinding the module attribute (setattr / monkeypatch) — empties _FAST and recomputes _REG_FAST.
# An entry is built only after validate() passed, so while _REG_FAST holds (every registry
# container is a watched one, no tagger, no exclusion) a hit's own registry re-check is known to
# pass and is skipped; otherwise the hit re-checks as before.
_REG_FAST = False


def _reg_changed():
    global _REG_FAST
    _FAST.clear()
    g = globals()
    s, x, t = g.get("SUPPORTED"), g.get("EXCLUSIONS"), g.get("INPUT_TAGGERS")
    _REG_FAST = (
        type(s) is _RegDict
        and "dtype" in s  # the re-check indexes both axes (a KeyError without them)
        and "layout" in s
        and all(type(v) is _RegList for v in s.values())
        and type(x) is _RegList
        and not x
        and type(t) is _RegDict
        and not t
    )


def _watched(base, names):
    def wrap(name):
        method = getattr(base, name)

        def watched(self, *args, **kwargs):
            result = method(self, *args, **kwargs)
            _reg_changed()
            return result

        watched.__name__ = name
        return watched

    return {name: wrap(name) for name in names}


_RegList = type(
    "_RegList",
    (list,),
    _watched(
        list,
        (
            "append",
            "extend",
            "insert",
            "remove",
            "pop",
            "clear",
            "sort",
            "reverse",
            "__setitem__",
            "__delitem__",
            "__iadd__",
            "__imul__",
        ),
    ),
)
_RegDict = type(
    "_RegDict",
    (dict,),
    _watched(dict, ("__setitem__", "__delitem__", "pop", "popitem", "clear", "update", "setdefault", "__ior__")),
)


class _ModuleWatch(type(__import__("sys").modules[__name__])):
    """This module's class: rebinding a registry name empties _FAST and recomputes _REG_FAST."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in ("SUPPORTED", "EXCLUSIONS", "INPUT_TAGGERS"):
            _reg_changed()

    def __delattr__(self, name):
        super().__delattr__(name)
        if name in ("SUPPORTED", "EXCLUSIONS", "INPUT_TAGGERS"):
            _reg_changed()


SUPPORTED = _RegDict((axis, _RegList(values)) for axis, values in SUPPORTED.items())
EXCLUSIONS = _RegList(EXCLUSIONS)
INPUT_TAGGERS = _RegDict(INPUT_TAGGERS)
__import__("sys").modules[__name__].__class__ = _ModuleWatch
_reg_changed()

_raw_deallocate = ttnn._ttnn.operations.core.deallocate
_raw_allocate = ttnn._ttnn.operations.core.allocate_tensor_on_device
_raw_generic_op = ttnn._ttnn.operations.generic.generic_op
_Tensor = ttnn.Tensor
_MemoryConfig = ttnn.MemoryConfig
# last_plan() of a program-free call (one shared dict; last_plan() callers only read it)
_NO_PROGRAM_PLAN = {"plan": "no_program", "d": 0, "regime": None}


class _Entry:
    __slots__ = (
        "spec",
        "dtype",
        "layout",
        "relayout",
        "out_mc",
        "out_spec",
        "region",
        "no_program",
        "is_l1",
        "plan",
        "main",
        "stage",
        "dram_sharded",
        "src_info",
        "relayout_key",
        "cb_base",
    )


def _build_entry(input_tensor, memory_config):
    """Miss path, before the release, after validate() passed."""
    device = input_tensor.device()
    in_mc = input_tensor.memory_config()
    e = _Entry()
    e.spec = input_tensor.spec
    e.dtype = input_tensor.dtype
    e.layout = input_tensor.layout
    e.out_mc = _out_memory_config(input_tensor, memory_config)
    e.out_spec = _out_spec(input_tensor, e.out_mc)
    e.relayout = not _same_placement(in_mc, e.out_mc)
    empty = input_tensor.buffer_num_pages() == 0
    e.region = 0 if empty else _pd.region_bytes(input_tensor.spec, device)
    e.no_program = empty or (not e.relayout and e.region == 0)
    e.is_l1 = in_mc.buffer_type == ttnn.BufferType.L1
    e.plan = "relayout" if e.relayout else ("l1_self" if e.is_l1 else "dram_stage")
    e.dram_sharded = e.out_mc.buffer_type == ttnn.BufferType.DRAM and e.out_mc.is_sharded()
    e.main = e.stage = e.src_info = e.relayout_key = e.cb_base = None
    if e.no_program:
        return e
    if e.relayout:
        e.src_info = _pd.relayout_source_info(input_tensor)
        e.relayout_key = _cache_key(input_tensor, "relayout", (str(e.out_mc),))
    elif e.is_l1:
        e.main = _cached(_cache_key(input_tensor, "l1_self"), lambda: _pd.build_l1_program(input_tensor))
        # the L1 staging alternative (chosen per call once d is known)
        e.stage = _cached(_cache_key(input_tensor, "l1_stage"), lambda: _pd.build_stage_program(input_tensor))
    else:
        e.main = _cached(_cache_key(input_tensor, e.plan), lambda: _pd.build_stage_program(input_tensor))
    return e


def _entry(input_tensor, memory_config, spec):
    # The caller has checked the types and that input_tensor is an allocated device tensor, and
    # inlines the common hit (the most recent entry of the bucket, registry unchanged).
    key = memory_config  # the knobs: _FAST is emptied whenever one is set (_KnobWatch)
    bucket = _FAST.get(key)
    if bucket is not None:
        # most recently used first: a repeated spec is one compare
        for i, e in enumerate(bucket):
            if e.spec == spec:
                # the registry may change between calls (tests narrow it): re-check the claim
                if (
                    INPUT_TAGGERS
                    or EXCLUSIONS
                    or e.dtype not in SUPPORTED["dtype"]
                    or e.layout not in SUPPORTED["layout"]
                ):
                    validate(input_tensor, memory_config)
                if i:
                    bucket.insert(0, bucket.pop(i))
                return e
    validate(input_tensor, memory_config)
    e = _build_entry(input_tensor, memory_config)
    _FAST.setdefault(key, []).insert(0, e)
    return e


def _dispatch(out, topology, descriptor):
    # ttnn.move's output carries the input's tensor topology when a program produced it (a
    # program-free answer keeps the fresh allocation's topology, as stock does).
    out.update_tensor_topology(topology)
    return _raw_generic_op([out], descriptor)


# ---------------------------------------------------------------------------
# Public entry point (ttnn.move's signature)
# ---------------------------------------------------------------------------
def gen_move(input_tensor: ttnn.Tensor, *, memory_config: ttnn.MemoryConfig | None = None) -> ttnn.Tensor:
    global _LAST_PLAN
    # Dynamic part of validate(), merged into the source-address snapshot: buffer_address() raises
    # RuntimeError (TT_FATAL) on a host or a released tensor; validate() then raises its own error
    # of the same kind (RuntimeError), and wrong argument types take validate()'s TypeError.
    if isinstance(input_tensor, _Tensor) and (memory_config is None or isinstance(memory_config, _MemoryConfig)):
        try:
            src_addr = input_tensor.buffer_address()
        except RuntimeError:
            validate(input_tensor, memory_config)
            raise
    else:
        validate(input_tensor, memory_config)
    spec = input_tensor.spec
    bucket = _FAST.get(memory_config)
    e = bucket[0] if bucket else None
    if (
        e is None
        or not e.spec == spec
        or not _REG_FAST
        and (INPUT_TAGGERS or EXCLUSIONS or e.dtype not in SUPPORTED["dtype"] or e.layout not in SUPPORTED["layout"])
    ):
        e = _entry(input_tensor, memory_config, spec)  # validates (fully on a miss)

    # Snapshot (before the release; nothing is allocated here).
    device = input_tensor.device()

    # Release, then allocate immediately (nothing in between). force=True always releases a device
    # tensor (Tensor::deallocate tombstones the storage), so no is_allocated() re-check.
    _raw_deallocate(input_tensor, True)
    out = _raw_allocate(e.out_spec, device)

    if e.no_program:
        _LAST_PLAN = _NO_PROGRAM_PLAN
        return out

    dst_addr = out.buffer_address()
    d = dst_addr - src_addr
    if not e.relayout:
        if d == 0:
            _LAST_PLAN = _NO_PROGRAM_PLAN
            return out
        if e.dram_sharded and not DRAM_SHARDED_MOVES:
            # Stock refuses a DRAM-sharded move that has to copy (after the release, as here).
            ttnn.deallocate(out)
            raise RuntimeError("gen_move: Only L1 buffers can have an associated circular buffer!")
        plan, program = e.plan, e.main
        region = e.region
        if e.is_l1 and _pd.l1_stage_wins(region, d):
            if e.cb_base is None:
                e.cb_base = _pd.l1_cb_base(device)
            if e.cb_base + e.stage.cb_bytes <= min(src_addr, dst_addr):
                # long self-move chain: stage through an L1 ring that lies below both buffers
                plan, program = "l1_stage", e.stage
        if abs(d) >= region:
            regime = "disjoint"
        else:
            regime = "ordered_up" if d > 0 else "ordered_down"
        _LAST_PLAN = {"plan": "one_program", "kind": plan, "d": d, "regime": regime}
        # the input's tensor topology: a tensor attribute, still readable after the release
        return _dispatch(out, input_tensor.tensor_topology(), program.mesh_descriptor(src_addr, dst_addr, device))

    # relayout: the released source and the new storage can only overlap in the same memory
    in_bt, out_bt = e.spec.memory_config.buffer_type, e.out_mc.buffer_type
    src_info, region = e.src_info, e.region
    overlap = False
    if in_bt == out_bt:
        out_region = _pd.region_bytes(out.spec, device)
        overlap = src_addr < dst_addr + out_region and dst_addr < src_addr + region
    mode = _pd.relayout_mode(src_info, overlap)
    if _pd.pull_wins(e.out_mc) and mode != _pd.RELAYOUT_TWO_PHASE:
        # into L1 shards on few cores: the shard cores pull their pages (stashing an overlapped
        # L1 source first) instead of every core pushing into the few shard cores
        stash = mode == _pd.RELAYOUT_STASH
        mode = "pull_stash" if stash else "pull"
        program = _cached(e.relayout_key + (mode,), lambda: _pd.build_pull_program(src_info, out, stash))
    else:
        program = _cached(e.relayout_key + (mode,), lambda: _pd.build_relayout_program(src_info, out, mode))
    if in_bt == ttnn.BufferType.L1 and _pd.l1_cb_base(device) + program.cb_bytes > src_addr:
        # the staging CB region (bottom of L1) would cover bytes of the released source
        raise RuntimeError(f"gen_move: staging {program.cb_bytes} B per core would cover the released L1 source")
    _LAST_PLAN = {
        "plan": "one_program",
        "kind": "relayout",
        "d": d,
        "regime": mode if isinstance(mode, str) else ("stream", "two_phase", "stash")[mode],
    }
    return _dispatch(out, input_tensor.tensor_topology(), program.mesh_descriptor(src_addr, dst_addr, device))
