"""topology_callsite candidate (Perf 3) -- a monkeypatch of the REAL op module, for the bench.

apply() swaps gen_move.__code__ (globals unchanged, so every alias of the function object runs it)
for a copy of HEAD's gen_move whose two dispatch tails are inlined:
    out.update_tensor_topology(input_tensor.tensor_topology())
    return _raw_generic_op((out,), program.mesh_descriptor(src_addr, dst_addr, device))
instead of `return _dispatch(out, input_tensor.tensor_topology(), program.mesh_descriptor(...))`
(one Python frame less, a 1-tuple instead of a 1-list). Same calls, same order of effects on the
device-visible state (the descriptor build touches no tensor). revert() restores HEAD.
Generated from HEAD's gen_move.py by a text substitution (see the notes dir README).
"""
from __future__ import annotations

import importlib

import ttnn  # noqa: F401  (names used by the copied body resolve in G's globals anyway)

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
_ORIG_CODE = G.gen_move.__code__


def _cand_gen_move(input_tensor: ttnn.Tensor, *, memory_config: ttnn.MemoryConfig | None = None) -> ttnn.Tensor:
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
        or INPUT_TAGGERS
        or EXCLUSIONS
        or e.dtype not in SUPPORTED["dtype"]
        or e.layout not in SUPPORTED["layout"]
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
        out.update_tensor_topology(input_tensor.tensor_topology())
        return _raw_generic_op((out,), program.mesh_descriptor(src_addr, dst_addr, device))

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
    out.update_tensor_topology(input_tensor.tensor_topology())
    return _raw_generic_op((out,), program.mesh_descriptor(src_addr, dst_addr, device))


def apply():
    G.gen_move.__code__ = _cand_gen_move.__code__


def revert():
    G.gen_move.__code__ = _ORIG_CODE
