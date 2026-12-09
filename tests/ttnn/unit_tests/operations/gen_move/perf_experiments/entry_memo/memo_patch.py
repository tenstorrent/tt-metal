"""entry_memo candidate (Perf 3, operator candidate 1) -- a monkeypatch of the REAL op module.

apply() swaps in, inside ttnn.operations.gen_move.gen_move (globals unchanged, so every alias of
the gen_move function object -- the package export, the golden suite's axes.observed -- runs it):
  * gen_move.__code__  <- _cand_gen_move.__code__  (memoized d != 0 same-spec hit, below)
  * _Entry             <- an _Entry with five memo slots (m_src, m_dst, m_plan, m_program, m_mesh)
  * _build_entry       <- original + memo slots cleared + dtype/layout canonicalised to the very
                          objects held in SUPPORTED (so the per-hit `in SUPPORTED[...]` re-check
                          short-circuits on identity; a narrowed/replaced registry still compares
                          by value and still re-validates)
and clears _FAST (old entries lack the slots). revert() restores everything.

Memo semantics (same-spec, non-relayout, d != 0): the whole decision -- l1_self vs l1_stage
(l1_stage_wins + cb_base check), regime, the _LAST_PLAN dict, the ready MeshProgramDescriptor --
is a pure function of (entry, src_addr, dst_addr) because knob setattr empties _FAST
(_KnobWatch) and cb_base is already cached per entry. A hit is taken only when (src, dst) equals
the entry's last pair AND the program's descriptor still holds that pair (a CachedProgram is
shared through _PROGRAM_CACHE by every entry with the same key, e.g. memory_config=None and an
explicit equal config); otherwise the full baseline path runs and refreshes the memo. A
DRAM-sharded entry is never memoised (DRAM_SHARDED_MOVES is a gen_move module global that
_KnobWatch does not watch). relayout, d == 0, no_program and error paths run the baseline code.
"""

from __future__ import annotations

import importlib
import types

G = importlib.import_module("ttnn.operations.gen_move.gen_move")

# names below resolve in G's globals once the code is swapped in; listed for linters only
_Tensor = _MemoryConfig = _FAST = INPUT_TAGGERS = EXCLUSIONS = SUPPORTED = None
validate = _entry = _raw_deallocate = _raw_allocate = _raw_generic_op = _NO_PROGRAM_PLAN = None
DRAM_SHARDED_MOVES = _pd = ttnn = _cached = _dispatch = None
_LAST_PLAN = None


def _cand_gen_move(input_tensor, *, memory_config=None):
    global _LAST_PLAN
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
        e = _entry(input_tensor, memory_config, spec)

    device = input_tensor.device()
    _raw_deallocate(input_tensor, True)
    out = _raw_allocate(e.out_spec, device)

    if e.no_program:
        _LAST_PLAN = _NO_PROGRAM_PLAN
        return out

    dst_addr = out.buffer_address()
    if not e.relayout:
        if dst_addr == src_addr:
            _LAST_PLAN = _NO_PROGRAM_PLAN
            return out
        # memo hit: same pair as this entry's last d != 0 call, program still patched with it
        if src_addr == e.m_src and dst_addr == e.m_dst:
            program = e.m_program
            if program._src == src_addr and program._dst == dst_addr:
                _LAST_PLAN = e.m_plan
                out.update_tensor_topology(input_tensor.tensor_topology())
                return _raw_generic_op([out], e.m_mesh)
        d = dst_addr - src_addr
        if e.dram_sharded and not DRAM_SHARDED_MOVES:
            ttnn.deallocate(out)
            raise RuntimeError("gen_move: Only L1 buffers can have an associated circular buffer!")
        plan, program = e.plan, e.main
        region = e.region
        if e.is_l1 and _pd.l1_stage_wins(region, d):
            if e.cb_base is None:
                e.cb_base = _pd.l1_cb_base(device)
            if e.cb_base + e.stage.cb_bytes <= min(src_addr, dst_addr):
                plan, program = "l1_stage", e.stage
        if abs(d) >= region:
            regime = "disjoint"
        else:
            regime = "ordered_up" if d > 0 else "ordered_down"
        plan_dict = {"plan": "one_program", "kind": plan, "d": d, "regime": regime}
        mesh = program.mesh_descriptor(src_addr, dst_addr, device)
        if not e.dram_sharded:
            e.m_src, e.m_dst, e.m_plan, e.m_program, e.m_mesh = src_addr, dst_addr, plan_dict, program, mesh
        _LAST_PLAN = plan_dict
        return _dispatch(out, input_tensor.tensor_topology(), mesh)

    d = dst_addr - src_addr
    in_bt, out_bt = e.spec.memory_config.buffer_type, e.out_mc.buffer_type
    src_info, region = e.src_info, e.region
    overlap = False
    if in_bt == out_bt:
        out_region = _pd.region_bytes(out.spec, device)
        overlap = src_addr < dst_addr + out_region and dst_addr < src_addr + region
    mode = _pd.relayout_mode(src_info, overlap)
    if _pd.pull_wins(e.out_mc) and mode != _pd.RELAYOUT_TWO_PHASE:
        stash = mode == _pd.RELAYOUT_STASH
        mode = "pull_stash" if stash else "pull"
        program = _cached(e.relayout_key + (mode,), lambda: _pd.build_pull_program(src_info, out, stash))
    else:
        program = _cached(e.relayout_key + (mode,), lambda: _pd.build_relayout_program(src_info, out, mode))
    if in_bt == ttnn.BufferType.L1 and _pd.l1_cb_base(device) + program.cb_bytes > src_addr:
        raise RuntimeError(f"gen_move: staging {program.cb_bytes} B per core would cover the released L1 source")
    _LAST_PLAN = {
        "plan": "one_program",
        "kind": "relayout",
        "d": d,
        "regime": mode if isinstance(mode, str) else ("stream", "two_phase", "stash")[mode],
    }
    return _dispatch(out, input_tensor.tensor_topology(), program.mesh_descriptor(src_addr, dst_addr, device))


_ORIG = {}


def _canon(value, allowed):
    for v in allowed:
        if v == value:
            return v
    return value


def apply():
    if _ORIG:
        return
    _ORIG["code"] = G.gen_move.__code__
    _ORIG["_Entry"] = G._Entry
    _ORIG["_build_entry"] = G._build_entry
    base_build = G._build_entry

    class _Entry:
        __slots__ = _ORIG["_Entry"].__slots__ + ("m_src", "m_dst", "m_plan", "m_program", "m_mesh")

    def _build_entry(input_tensor, memory_config):
        e = base_build(input_tensor, memory_config)
        e.m_src = e.m_dst = e.m_plan = e.m_program = e.m_mesh = None
        e.dtype = _canon(e.dtype, G.SUPPORTED["dtype"])
        e.layout = _canon(e.layout, G.SUPPORTED["layout"])
        return e

    G._Entry = _Entry
    G._build_entry = _build_entry
    G.gen_move.__code__ = types.FunctionType(_cand_gen_move.__code__, G.__dict__).__code__
    G._FAST.clear()


def revert():
    if not _ORIG:
        return
    G.gen_move.__code__ = _ORIG["code"]
    G._Entry = _ORIG["_Entry"]
    G._build_entry = _ORIG["_build_entry"]
    _ORIG.clear()
    G._FAST.clear()
