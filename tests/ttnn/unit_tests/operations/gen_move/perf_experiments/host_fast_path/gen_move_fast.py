# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""host_fast_path candidate: gen_move() with a one-lookup host fast path (perf tournament 1).

Imports the real op's modules (never edits them). Same behaviour as gen_move.gen_move:

* hot path (key hit, same placement = l1_self / l1_stage / dram_stage): ONE dict lookup by a cheap
  value key (memory_config arg, input MemoryConfig, page count, page size, knob tuple; all hash by value),
  verified by full TensorSpec equality (TensorSpec hashes by id, so it cannot be the key itself);
  the entry holds out spec, region bytes, plan and prebuilt ProgramDescriptor(s) whose
  custom_program_hash is the structural hash generic_op would compute (computed once), and whose
  two common RT values (src, dst) are patched in place per call.
* d = 0 / empty / region 0: returns right after the allocation (no key, no descriptor, no topology).
* miss, any doubt (SUPPORTED / EXCLUSIONS / INPUT_TAGGERS changed, spec mismatch) or a relayout:
  the real op's gen_move (unchanged slow path), so every error and branch stays the op's own.

Variant flags (module globals; the bench sets them):
  PREBUILT_DESC  True: reuse the entry's ProgramDescriptor (patch src/dst in place, custom hash set)
                 False: CachedProgram.descriptor(src, dst) per call (the op's current way)
  RAW_BINDINGS   True: undecorated ttnn._ttnn bindings for deallocate / allocate / generic_op
"""

from __future__ import annotations

import importlib

import ttnn

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
_pd = importlib.import_module("ttnn.operations.gen_move.gen_move_program_descriptor")

PREBUILT_DESC = True
RAW_BINDINGS = True
LEAN_KEY = True  # key without the input MemoryConfig (the spec check covers it) and inlined knob reads

_Tensor = ttnn.Tensor
_MC = ttnn.MemoryConfig
_DEVICE = ttnn.StorageType.DEVICE
_L1 = ttnn.BufferType.L1
_DRAM = ttnn.BufferType.DRAM

_raw_dealloc = ttnn._ttnn.operations.core.deallocate
_raw_alloc = ttnn._ttnn.operations.core.allocate_tensor_on_device
_raw_generic = ttnn._ttnn.operations.generic.generic_op

# key -> [_Entry, ...]. key = (memory_config arg, input MemoryConfig, page count, page size, knobs): all
# hash by value (ttnn Shape, Tile and TensorSpec hash by id, so none of them can be in the key). The
# entries under one key are told apart by full TensorSpec equality (C++ compare, ~0.2 us).
_FAST = {}
MISSES = 0  # entry builds (bench reports it: must stay at the warm-up count)


def _knobs():
    # every knob _cache_key carries today (module globals tests mutate)
    return (
        _pd.MAX_CHUNK_BYTES,
        _pd.INFLIGHT_DEPTH,
        _pd.NUM_MOVERS,
        _pd.dram_knobs(),
        _pd.relayout_knobs(),
        _pd.pull_knobs(),
    )


def _knobs_inline():
    # the same values as _knobs() (dram_knobs / relayout_knobs / pull_knobs read inline), flat
    p = _pd
    return (
        p.MAX_CHUNK_BYTES,
        p.INFLIGHT_DEPTH,
        p.NUM_MOVERS,
        p.PROFILE_ZONES,
        p.STAGE_SLOT_BYTES,
        p.RESIDUE_CHUNK_BYTES,
        p.STAGE_DEPTH,
        p.STAGE_READ_BATCH,
        p.MIN_SEG_BYTES,
        p.MOVERS_PER_BANK_MAX,
        p.STAGE_MIN_CHAIN,
        p.DRAM_LOCAL_CORES,
        p.RELAYOUT_BLOCK_PAGES,
        p.RELAYOUT_DEPTH,
        p.RELAYOUT_STRIDED,
        p.PULL_BARRIER_PAGES,
        p.PULL_MAX_SHARD_CORES,
    )


class _Plan:
    """One program of an entry: the op's CachedProgram plus a prebuilt descriptor patched in place."""

    __slots__ = ("program", "desc", "args", "patch", "cb_bytes")

    def __init__(self, program):
        self.program = program
        self.cb_bytes = getattr(program, "cb_bytes", 0)
        desc = ttnn.ProgramDescriptor(
            kernels=list(program.kernels), semaphores=list(program.semaphores), cbs=list(program.cbs)
        )
        # the structural hash generic_op would walk on every call; RT values are not part of it
        desc.custom_program_hash = ttnn.compute_program_descriptor_hash(desc)
        self.desc = desc
        # VectorUInt32 handles into desc's own kernel vector (reference, not copy)
        self.args = [k.common_runtime_args for k in desc.kernels]
        fns = program.common_args
        default = all(len(list(h)) == 2 for h in self.args) and all(list(f(11, 22)) == [11, 22] for f in fns)
        if default and len(self.args) == 2:
            a0, a1 = self.args

            def patch(s, d):
                a0[0] = s
                a0[1] = d
                a1[0] = s
                a1[1] = d

        elif default and len(self.args) == 1:
            a0 = self.args[0]

            def patch(s, d):
                a0[0] = s
                a0[1] = d

        else:
            pairs = list(zip(self.args, fns))

            def patch(s, d):
                for h, f in pairs:
                    for i, v in enumerate(f(s, d)):
                        h[i] = v

        self.patch = patch

    def descriptor(self, src, dst):
        if PREBUILT_DESC:
            self.patch(src, dst)
            return self.desc
        return self.program.descriptor(src, dst)


class _Entry:
    __slots__ = (
        "relayout",
        "spec",
        "out_spec",
        "dtype",
        "layout",
        "no_program",
        "is_l1",
        "plan",
        "main",
        "stage",
        "region",
        "dram_sharded",
    )


def _build_entry(x, memory_config):
    """Miss path, before the release (validate() already passed). None = not a fast-path call."""
    in_mc = x.memory_config()
    out_mc = G._out_memory_config(x, memory_config)
    e = _Entry()
    e.spec = x.spec
    e.relayout = not G._same_placement(in_mc, out_mc)
    if e.relayout:
        return e  # relayout: the op's own path (remembered, so a hit skips straight to it)
    device = x.device()
    e.out_spec = G._out_spec(x, out_mc)
    e.dtype = x.dtype
    e.layout = x.layout
    empty = x.buffer_num_pages() == 0
    e.region = 0 if empty else _pd.region_bytes(x.spec, device)
    e.no_program = empty or e.region == 0
    e.is_l1 = in_mc.buffer_type == _L1
    e.plan = "l1_self" if e.is_l1 else "dram_stage"
    e.dram_sharded = out_mc.buffer_type == _DRAM and out_mc.is_sharded()
    e.main = e.stage = None
    if not e.no_program:
        # same CachedPrograms (and same keys) as the op's _PROGRAM_CACHE
        if e.is_l1:
            e.main = _Plan(G._cached(G._cache_key(x, "l1_self"), lambda: _pd.build_l1_program(x)))
            e.stage = _Plan(G._cached(G._cache_key(x, "l1_stage"), lambda: _pd.build_stage_program(x)))
        else:
            e.main = _Plan(G._cached(G._cache_key(x, e.plan), lambda: _pd.build_stage_program(x)))
    return e


def gen_move(input_tensor, *, memory_config=None):
    # cheap dynamic part of validate(); anything that would raise goes to the op (same errors)
    if not (
        isinstance(input_tensor, _Tensor)
        and (memory_config is None or isinstance(memory_config, _MC))
        and input_tensor.storage_type() == _DEVICE
        and input_tensor.is_allocated()
    ):
        return G.gen_move(input_tensor, memory_config=memory_config)
    spec = input_tensor.spec
    if LEAN_KEY:
        key = (memory_config, input_tensor.buffer_num_pages(), input_tensor.buffer_page_size(), _knobs_inline())
    else:
        key = (
            memory_config,
            input_tensor.memory_config(),
            input_tensor.buffer_num_pages(),
            input_tensor.buffer_page_size(),
            _knobs(),
        )
    bucket = _FAST.get(key)
    e = None
    if bucket is not None:
        for c in bucket:
            if c.spec == spec:
                e = c
                break
    if e is None:
        G.validate(input_tensor, memory_config)  # raises exactly what the op raises
        e = _build_entry(input_tensor, memory_config)
        _FAST.setdefault(key, []).append(e)
        global MISSES
        MISSES += 1
    if (
        e.relayout
        or G.INPUT_TAGGERS
        or G.EXCLUSIONS
        or e.dtype not in G.SUPPORTED["dtype"]
        or e.layout not in G.SUPPORTED["layout"]
    ):
        return G.gen_move(input_tensor, memory_config=memory_config)

    device = input_tensor.device()
    src_addr = input_tensor.buffer_address()
    # Release, then allocate immediately (nothing in between).
    if RAW_BINDINGS:
        _raw_dealloc(input_tensor, True)
    else:
        ttnn.deallocate(input_tensor, force=True)
    if input_tensor.is_allocated():
        raise RuntimeError("gen_move: input_tensor storage could not be released")
    out = _raw_alloc(e.out_spec, device) if RAW_BINDINGS else ttnn.allocate_tensor_on_device(e.out_spec, device)

    if e.no_program:
        G._LAST_PLAN = {"plan": "no_program", "d": 0, "regime": None}
        return out
    dst_addr = out.buffer_address()
    d = dst_addr - src_addr
    if d == 0:
        G._LAST_PLAN = {"plan": "no_program", "d": 0, "regime": None}
        return out
    if e.dram_sharded and not G.DRAM_SHARDED_MOVES:
        ttnn.deallocate(out)
        raise RuntimeError("gen_move: Only L1 buffers can have an associated circular buffer!")
    plan, prog = e.plan, e.main
    region = e.region
    if (
        e.is_l1
        and _pd.l1_stage_wins(region, d)
        and _pd.l1_cb_base(device) + e.stage.cb_bytes <= min(src_addr, dst_addr)
    ):
        plan, prog = "l1_stage", e.stage
    if abs(d) >= region:
        regime = "disjoint"
    else:
        regime = "ordered_up" if d > 0 else "ordered_down"
    G._LAST_PLAN = {"plan": "one_program", "kind": plan, "d": d, "regime": regime}
    # topology of the released input (a tensor attribute, unchanged by the release)
    out.update_tensor_topology(input_tensor.tensor_topology())
    desc = prog.descriptor(src_addr, dst_addr)
    if RAW_BINDINGS:
        return _raw_generic([out], desc)
    return ttnn.generic_op([out], desc)
