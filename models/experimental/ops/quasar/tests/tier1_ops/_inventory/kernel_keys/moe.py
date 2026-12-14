# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kernel keys + shrinking for the MoE / DeepSeek-prefill op family of the tier-1 inventory.

Plain python (no ttnn / torch import).  See moe.md next to this file for the per-op selection tables,
the Quasar port status of every op and the file:line citations into ttnn/cpp/ttnn/operations/**.

    kernel_key(record) -> tuple   first element = predicted program factory (or composite path),
                                  then the path-deciding properties.
    shrink(record)     -> dict    NEW record with the smallest shapes / mesh that keep the key.

Multi-device ops (dispatch / combine / dispatch_fabric2d / offset_cumsum's internal all_gather) follow the
ccl.py convention: the key carries the ring class (line2 / line3+ / ring_even ...) and shrink() rewrites
record["mesh"]["shape"], record["ccl"]["ring_size"] and record["ccl"]["wraps"].

MoE shrink keeps experts_per_chip and num_experts_per_tok (top-k) -- they select code paths and DFB/CB
layouts -- and shrinks tokens / hidden.  num_routed_experts is re-derived from the (possibly smaller)
dispatch group: TESTS MUST DRAW EXPERT INDICES BELOW THE SHRUNK num_routed_experts.

QUASAR_STATUS[op] says whether the op can build for Quasar at all (see moe.md).
"""

from __future__ import annotations

import copy
import math
import os
import re
import sys

UNRESOLVED = "UNRESOLVED"

try:  # same-directory ccl module (all_gather sub-key, ring classes, wrap-wiring guess)
    from . import ccl as _ccl  # type: ignore
except ImportError:  # pragma: no cover - run as a script
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ccl as _ccl  # type: ignore


class _Unresolved(Exception):
    pass


# --------------------------------------------------------------------------------------------
# ops
# --------------------------------------------------------------------------------------------
_DP = "ttnn.experimental.deepseek_prefill."
_QDP = "ttnn.experimental.quasar.deepseek_prefill."
_DP_OPS = [
    "combine",
    "dispatch",
    "dispatch_fabric2d",
    "extract",
    "insert",
    "masked_bincount",
    "mhc_split_sinkhorn",
    "moe_grouped_topk",
    "offset_cumsum",
    "post_combine_reduce",
    "rotary_embedding_indexed",
    "unified_routed_expert_moe",
    "update_padded_kv_cache",
]
_OTHER_OPS = [
    "ttnn.experimental.deepseek.moe.deepseek_moe_gate",
    "ttnn.experimental.deepseek_moe_post_combine_tilize",
    "ttnn.experimental.moe_gpt",
    "ttnn.experimental.topk_router_gpt",
    "ttnn.moe_routing_remap",
    "ttnn.dram_prefetcher",
    "ttnn.manual_seed",
]
OPS = [_DP + o for o in _DP_OPS] + [_QDP + o for o in _DP_OPS] + _OTHER_OPS

# Can the op build / run on Quasar on this branch?  (moe.md "Quasar status" has the citations.)
_PORTED = "PORTED: Quasar copy is Metal 2.0 (ProgramSpec/DFB) -> call ttnn.experimental.quasar.deepseek_prefill.<op>"
_GEN1 = (
    "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar copy) -> "
    "TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/impl/kernels/kernel.hpp:671-673)"
)
QUASAR_STATUS = {
    "extract": _PORTED,
    "insert": _PORTED,
    "masked_bincount": _PORTED + "; fixed 8-core row (0,0)-(7,0) -> needs 8 cores, not the 2-node emulator",
    "mhc_split_sinkhorn": _PORTED,
    "offset_cumsum": _PORTED
    + " for the device op; its composite all_gather is a CCL -> multi-device not runnable on Quasar",
    "post_combine_reduce": _PORTED,
    "rotary_embedding_indexed": _PORTED + " (mainline is Metal 2.0 too)",
    "moe_grouped_topk": _GEN1,
    "unified_routed_expert_moe": _GEN1 + "; also BFLOAT8_B-only (x / output / weights) -> unreachable on Quasar",
    "update_padded_kv_cache": _GEN1,
    "combine": _GEN1 + "; fabric CCL (multi-device) -> no Quasar fabric",
    "dispatch": _GEN1 + "; fabric CCL (multi-device) -> no Quasar fabric",
    "dispatch_fabric2d": _GEN1 + "; needs a wrapped ring of >=4 devices",
    "ttnn.experimental.deepseek.moe.deepseek_moe_gate": (
        "HOST OK (Metal 2.0) but compute JIT FAILS: custom LLK headers only for BLACKHOLE / else WORMHOLE_B0 "
        "(device/kernel_includes/tt_metal/include/compute_kernel_api/deepseek_moe_gate.h:11-18)"
    ),
    "ttnn.experimental.deepseek_moe_post_combine_tilize": "Metal 2.0 (KernelSpec/DFB, fast_tilize has a Quasar path) -> buildable",
    "ttnn.experimental.moe_gpt": (
        _GEN1 + "; Bfp4_b weight CB hard-coded (moe_gpt_program_factory.cpp:94) and one matmul core per "
        "DRAM bank (12 WH) -> unreachable on Quasar"
    ),
    "ttnn.experimental.topk_router_gpt": (
        "Metal 2.0 host, but needs >= 8 DRAM-bank-aligned worker cores (topk_router_gpt_program_factory.cpp:99-106); "
        "Quasar (tt-sim soc quasar_32_arch_ttsim.yaml) has 2 DRAM channels -> TT_FATAL"
    ),
    "ttnn.moe_routing_remap": _GEN1,
    "ttnn.dram_prefetcher": (
        "global_cb path = DramPrefetcherProgramFactory (Gen1 KernelDescriptor) -> FATAL on Quasar; the "
        "prefetcher_pipes path (DramPrefetcherPipeSpecFactory, Metal 2.0) is the Quasar route"
    ),
    "ttnn.manual_seed": "Metal 2.0 -> buildable (rand.h compute path unverified on Quasar)",
}


def _short(op):
    for p in (_QDP, _DP):
        if op.startswith(p):
            return op[len(p) :]
    return op


def quasar_status(op):
    return QUASAR_STATUS.get(_short(op), "unknown")


# --------------------------------------------------------------------------------------------
# value decoding
# --------------------------------------------------------------------------------------------
_BFP = ("BFLOAT8_B", "BFLOAT4_B")


def _raw(r, name, pos=None):
    kw = r.get("kwargs") or {}
    if name is not None and name in kw:
        return kw[name]
    args = r.get("args") or []
    if pos is not None and pos < len(args):
        return args[pos]
    return None


def _is_expr(v):
    return isinstance(v, dict) and v.get("k") == "expr"


def _val(r, name, pos=None, default=None, need=True):
    """Decode a scalar/literal argument.  expr -> _Unresolved when `need`, else default."""
    v = _raw(r, name, pos)
    if v is None:
        return default
    if _is_expr(v):
        if need:
            raise _Unresolved("%s=%s" % (name, v.get("v")))
        return default
    if isinstance(v, dict) and v.get("k") in ("lit", "dtype", "layout", "acts"):
        v = v.get("v")
    return default if v is None else v


def _present(r, name, pos=None):
    """Optional tensor / value given (not None)?  expr counts as present."""
    v = _raw(r, name, pos)
    if v is None:
        return False
    if isinstance(v, dict) and v.get("k") == "lit" and v.get("v") is None:
        return False
    return True


def _is_t(v):
    return isinstance(v, dict) and v.get("k") == "t"


def _tensor(r, name, pos=None, need=True):
    v = _raw(r, name, pos)
    if v is None or (isinstance(v, dict) and v.get("k") == "lit" and v.get("v") is None):
        return None
    if isinstance(v, dict) and v.get("k") == "tlist":
        v = (v.get("v") or [None])[0]
    if not _is_t(v):
        if need:
            raise _Unresolved("%s=%s" % (name, (v or {}).get("v") if isinstance(v, dict) else v))
        return None
    for d in v.get("shape") or []:
        if not isinstance(d, int):
            raise _Unresolved("%s shape %r" % (name, v.get("shape")))
    return v


def _slot(r, name, pos):
    """('kw', name) or ('arg', pos) locator of an argument that is present."""
    if name in (r.get("kwargs") or {}):
        return ("kw", name)
    if pos is not None and pos < len(r.get("args") or []):
        return ("arg", pos)
    return None


def _get(r, loc):
    return r["kwargs"][loc[1]] if loc[0] == "kw" else r["args"][loc[1]]


def _set(r, loc, v):
    if loc[0] == "kw":
        r["kwargs"][loc[1]] = v
    else:
        r["args"][loc[1]] = v


def _setv(r, name, pos, value):
    loc = _slot(r, name, pos)
    if loc is None:
        r.setdefault("kwargs", {})[name] = {"k": "lit", "v": value}
    else:
        _set(r, loc, {"k": "lit", "v": value})


def _mem(t):
    return (t or {}).get("mem") or {}


def _mem_layout(t):
    return _mem(t).get("layout", "INTERLEAVED")


def _sharded(t):
    return _mem_layout(t) not in (None, "INTERLEAVED")


def _rup(x, m):
    return -(-x // m) * m


# --------------------------------------------------------------------------------------------
# dtype: no shrunk record keeps BFLOAT8_B / BFLOAT4_B.  None of the ops here accepts MX in validate
# (they list BFLOAT8_B/BFLOAT16 or Bfp4_b/Bfp8_b/Float16_b explicitly), so bfp -> BFLOAT16.
# --------------------------------------------------------------------------------------------
def _walk_tensors(obj):
    if isinstance(obj, dict):
        if obj.get("k") == "t":
            yield obj
        elif obj.get("k") == "tlist":
            for t in obj.get("v") or []:
                if _is_t(t):
                    yield t
    elif isinstance(obj, list):
        for x in obj:
            yield from _walk_tensors(x)


def _all_tensors(r):
    for a in r.get("args") or []:
        yield from _walk_tensors(a)
    for a in (r.get("kwargs") or {}).values():
        yield from _walk_tensors(a)
    for a in r.get("outs") or []:
        yield from _walk_tensors(a)


def _debfp(r, why):
    changed = []
    for t in _all_tensors(r):
        if t.get("dtype") in _BFP:
            changed.append(t["dtype"])
            t["dtype"] = "BFLOAT16"
    for v in list((r.get("kwargs") or {}).values()) + list(r.get("args") or []):
        if isinstance(v, dict) and v.get("k") == "dtype" and v.get("v") in _BFP:
            changed.append(v["v"])
            v["v"] = "BFLOAT16"
    if changed:
        _note(r, "dtype %s -> BFLOAT16 (%s)" % ("/".join(sorted(set(changed))), why))
    return bool(changed)


def _note(r, s):
    n = r.get("notes") or ""
    r["notes"] = (n + " | " if n else "") + s


# --------------------------------------------------------------------------------------------
# mesh helpers (ccl.py convention)
# --------------------------------------------------------------------------------------------
def _mesh(r):
    s = (r.get("mesh") or {}).get("shape") or [1, 1]
    if len(s) == 1:
        s = [1, s[0]]
    return [int(x) for x in s]


def _axis_n(r, axis):
    m = _mesh(r)
    if axis in (0, 1):
        return m[axis]
    return m[0] * m[1]


def _set_axis_mesh(r, axis, n, wraps=None):
    shape = [n, 1] if axis == 0 else [1, n]
    r.setdefault("mesh", {})["shape"] = shape
    c = r.get("ccl")
    if c is not None:
        c["ring_size"] = n
        c["cluster_axis"] = axis
        c["wraps"] = bool(wraps)


def _set_single_mesh(r):
    r.setdefault("mesh", {})["shape"] = [1, 1]


def _topo_req(r, default="Linear"):
    t = _val(r, "topology", need=False) or (r.get("ccl") or {}).get("topology") or default
    t = str(t)
    for p in ("ttnn.ccl.Topology.", "ttnn.Topology.", "Topology."):
        if t.startswith(p):
            t = t[len(p) :]
    return t


def _usable_topo(r, axis, n, req):
    """get_usable_topology (ccl_common.cpp:227-250): Ring only on a wrap-wired axis."""
    if req in ("Ring", "Torus") and not _ccl._wires(r, axis, n):
        return "Linear"
    return req


def _fabric_dim(r):
    f = str((r.get("ccl") or {}).get("fabric") or "1D").upper().replace("FABRIC_", "")
    return "2D" if f.startswith("2D") else "1D"


# --------------------------------------------------------------------------------------------
# tensor builders
# --------------------------------------------------------------------------------------------
_DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
_L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}


def _T(shape, dtype="BFLOAT16", layout="TILE", mem=None):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": copy.deepcopy(mem or _DRAM)}


def _reshape(t, shape):
    t["shape"] = list(shape)


# ============================================================================================
# per-op keys
# ============================================================================================
# ---- extract / insert (QX = experimental/quasar/deepseek_prefill) ---------------------------
def _key_extract(r):
    # One factory; kernels are pure tile copies.  dtype only sets the DFB data format.
    # QX extract/device/extract_device_operation.cpp:73-86, extract_program_factory.cpp:92-219
    _tensor(r, "global_tensor", 0)
    return ("ExtractProgramFactory",)


def _key_insert(r):
    # QX insert/device/insert_program_factory.cpp:91-219
    _tensor(r, "global_tensor", 0)
    _tensor(r, "local_tensor", 1)
    return ("InsertProgramFactory",)


def _shrink_extract(r):
    g = _tensor(r, "global_tensor", 0)
    _reshape(g, [64, 64])
    _setv(r, "max_dispatched_tokens_per_expert", 5, 32)
    _note(
        r,
        "shrink: global [64,64] (2 tile rows), max_dispatched_tokens_per_expert=32; start/counts/"
        "global_expert_idx_table are UINT32 RM DRAM [1,E] / [1,experts_per_chip]: generate with "
        "start[e]+ceil32(counts[e]) <= 64 rows and counts <= 32",
    )


def _shrink_insert(r):
    g = _tensor(r, "global_tensor", 0)
    loc = _tensor(r, "local_tensor", 1)
    _reshape(g, [64, 64])
    _reshape(loc, [32, 64])
    _note(r, "shrink: global [64,64], local [32,64]; index tensors as for extract")


# ---- masked_bincount -------------------------------------------------------------------------
def _key_masked_bincount(r):
    # QX masked_bincount/device/masked_bincount_program_factory.cpp:51-55 fixed 8-core row; single reader kernel
    _tensor(r, "input_tensor", 0)
    return ("MaskedBincountProgramFactory",)


def _shrink_masked_bincount(r):
    t = _tensor(r, "input_tensor", 0)
    _reshape(t, [128, t["shape"][-1]])  # tokens % 8 == 0 (validate :25-31); 16 rows/core as in minimax
    _note(r, "shrink: tokens=128 (must be %8); op always uses the fixed 8-core row (0,0)-(7,0)")


# ---- mhc_split_sinkhorn ---------------------------------------------------------------------
def _key_mhc(r):
    mixes = _tensor(r, "mixes", 0)
    # sharded -> reader_mhc_split_sinkhorn_sharded.cpp + SHARDED_OUTPUTS define
    # QX mhc_split_sinkhorn/device/mhc_split_sinkhorn_program_factory.cpp:128-192
    return ("MhcSplitSinkhornProgramFactory", "sharded" if _sharded(mixes) else "interleaved")


def _shrink_mhc(r):
    mixes = _tensor(r, "mixes", 0)
    s = list(mixes["shape"])
    s[-2] = 64  # 2 token tiles -> 2 cores
    if _sharded(mixes):
        mixes["mem"]["shard"]["grid"] = [[0, 0, 1, 0]]
        mixes["mem"]["shard"]["shape"] = [32, 32]
    _reshape(mixes, s)
    c = _tensor(r, "consts", 1, need=False)
    if c is not None and math.prod(c["shape"]) != 8 * 1024:
        _reshape(c, [8, 32, 32])
        c["dtype"], c["layout"] = "FLOAT32", "TILE"
        _note(r, "consts fixed to [8,32,32] FLOAT32 TILE (validate :29 requires exactly 8 tiles)")
    _note(r, "shrink: T=64 (2 token tiles, 2 cores); MHC_MAX_CORES env pins 1 core")


# ---- offset_cumsum (composite) ---------------------------------------------------------------
def _hist_len(r):
    v = _raw(r, "input_tensor", 0)
    if _is_t(v):
        return int(v["shape"][-1])
    if _is_expr(v):
        m = re.search(r"\[1,\s*(\d+)\]", str(v.get("v"))) or re.search(r"(\d+) experts", str(v.get("v")))
        if m:
            return int(m.group(1))
    raise _Unresolved("input_tensor histogram length")


def _ag_record(r, n_override=None):
    axis = _val(r, "cluster_axis", 1, default=0)
    e = _hist_len(r)
    rr = {
        "op": "ttnn.all_gather",
        "args": [_T([1, e], "UINT32", "ROW_MAJOR", _mem_of_cfg(r))],
        "kwargs": {"dim": {"k": "lit", "v": 0}, "cluster_axis": {"k": "lit", "v": axis}},
        "mesh": copy.deepcopy(r.get("mesh") or {"shape": [1, 1]}),
        "ccl": copy.deepcopy(r.get("ccl") or {}),
        "multi_device": True,
    }
    rr["ccl"]["cluster_axis"] = axis
    rr["ccl"]["topology"] = None
    rr["ccl"]["dim"] = 0
    if n_override is not None:
        rr["mesh"]["shape"] = [n_override, 1] if axis == 0 else [1, n_override]
        rr["ccl"]["ring_size"] = n_override
    else:
        rr["ccl"]["ring_size"] = _axis_n(r, axis)
    nl = _val(r, "num_links", 2, default=None, need=False)
    if nl is not None:
        rr["kwargs"]["num_links"] = {"k": "lit", "v": nl}
    return rr


def _mem_of_cfg(r):
    m = _raw(r, "memory_config", 4)
    if isinstance(m, dict) and m.get("k") == "mem":
        return {k: m.get(k) for k in ("layout", "buffer", "shard")}
    return _DRAM


def _key_offset_cumsum(r):
    # QX offset_cumsum/offset_cumsum.cpp:20-46: reshape -> ttnn::all_gather(dim 0, cluster_axis) ->
    # quasar to_layout(ROW_MAJOR) -> prim OffsetCumsumProgramFactory (1 core, offset_cumsum_program_factory.cpp:83)
    ag = _ccl.kernel_key(_ag_record(r))
    if ag and ag[0] == UNRESOLVED:
        raise _Unresolved("all_gather sub-key %r" % (ag,))
    return ("composite:all_gather+to_layout+OffsetCumsumProgramFactory", ag)


def _shrink_offset_cumsum(r):
    axis = _val(r, "cluster_axis", 1, default=0)
    n = _axis_n(r, axis)
    k0 = _key_offset_cumsum(r)
    for n2 in range(2 if n >= 2 else 1, n + 1):
        if ("composite:all_gather+to_layout+OffsetCumsumProgramFactory", _ccl.kernel_key(_ag_record(r, n2))) == k0:
            _set_axis_mesh(r, axis, n2, _ccl._wires(r, axis, n2))
            break
    _setv(r, "num_links", 2, 1)
    _note(
        r,
        "shrink: histogram = masked_bincount output [E] UINT32 RM (generate; E kept); mesh along cluster_axis "
        "reduced to the smallest ring size with the same all_gather sub-key",
    )


# ---- post_combine_reduce ---------------------------------------------------------------------
def _pcr_shapes(r):
    co = _tensor(r, "combine_output", 0)
    w = _tensor(r, "weights", 1)
    return co, w


def _key_post_combine_reduce(r):
    co, w = _pcr_shapes(r)
    skip = _present(r, "indices", 2)  # USE_DISPATCH_TABLE_SKIP (compute :28-136, writer :56-164)
    row_idx = _present(r, "combine_row_index", 6)  # ROW_INDEXED (reader :39-98)
    if row_idx:
        raise _Unresolved("combine_row_index: logical combine shape derived from row index")
    per_token = len(w["shape"]) + 1 == len(co["shape"])  # WEIGHTS_PER_TOKEN (program_factory.cpp:126)
    return (
        "PostCombineReduceProgramFactory",
        "dispatch_skip" if skip else "no_skip",
        "weights_per_token" if per_token else "weight_per_page",
        "row_indexed" if row_idx else "dense",
    )


def _shrink_post_combine_reduce(r):
    co, w = _pcr_shapes(r)
    ed = int(_val(r, "expert_dim", 4, default=3))
    cs = list(co["shape"])
    # tokens = prod(dims before expert_dim) -> 64 (2 x 32-token chunks -> 2 cores, program_factory.cpp:96-115)
    new = [1] * ed
    new[-1] = 64
    cs = new + cs[ed:]
    cs[-1] = 64  # emb_dim % 32 == 0, <= 8 DFB tiles
    _reshape(co, cs)
    ws = list(w["shape"])
    if len(ws) + 1 == len(co["shape"]):
        _reshape(w, new + ws[ed:])
    else:
        _reshape(w, new + ws[ed:])
    idx = _tensor(r, "indices", 2, need=False)
    if idx is not None:
        s = list(idx["shape"])
        s[-2] = 64
        _reshape(idx, s)
    _note(r, "shrink: 64 tokens (2 chunks/cores), emb_dim 64; experts dim (top-k) kept")


# ---- rotary_embedding_indexed ----------------------------------------------------------------
_QSR_GRID = (8, 4)  # tt-sim Quasar compute grid


def _rope_flags(inp, cos, rotary_dim, grid=_QSR_GRID):
    b, h, s, w = inp["shape"]
    seq_t = _rup(s, 32) // 32
    ncores = grid[0] * grid[1]
    bpf = min(b, ncores)
    spf = min(ncores // bpf, seq_t)
    hpf = min(h, ncores // (bpf * spf))
    hpc = -(-h // hpf)
    rows = (-(-seq_t // spf)) * hpc
    freq_per_head = cos["shape"][1] == h
    reload = rows > 8 or freq_per_head  # rotary_embedding_indexed_device_operation.cpp:489
    copy_tiles = w > rotary_dim  # writer if constexpr (copy_tiles > 0), writer_rotary_embedding_indexed.cpp:80
    return reload, copy_tiles, freq_per_head


def _key_rope_indexed(r):
    inp = _tensor(r, "input", 0)
    cos = _tensor(r, "cos", 1)
    _tensor(r, "sin", 2)
    rd = _val(r, "rotary_dim", None, default=None, need=True) or inp["shape"][-1]
    reload, copy_tiles, _ = _rope_flags(inp, cos, rd)
    has_meta = _is_t(_raw(r, "kv_actual_global", 4))  # tensor overload -> HAS_METADATA (:597-600)
    rm_out = bool(_val(r, "row_major_output", None, default=False))
    has_prefix = _present(r, "concat_prefix", None)
    return (
        "MeshWorkloadFactory",
        "RELOAD_IMPL=%d" % int(reload),
        "ROW_MAJOR_OUTPUT=%d" % int(rm_out),
        "HAS_METADATA" if has_meta else "scalar_kv",
        "copy_tiles" if (copy_tiles or has_prefix) else "no_copy",
    )


def _shrink_rope_indexed(r):
    k0 = _key_rope_indexed(r)
    inp = _tensor(r, "input", 0)
    cos = _tensor(r, "cos", 1)
    sin = _tensor(r, "sin", 2)
    b, h, s, w = inp["shape"]
    rd = _val(r, "rotary_dim", None, default=None) or w
    best = None
    for h2 in sorted({1, 2, h}):
        if h2 > h:
            continue
        for s2 in (32, 64, s):
            if s2 > s:
                continue
            t = dict(inp, shape=[b, h2, s2, w])
            c = dict(cos, shape=[1, cos["shape"][1] if cos["shape"][1] != h else h2, max(s2, 32), cos["shape"][-1]])
            reload, ct, _ = _rope_flags(t, c, rd)
            kk = ("MeshWorkloadFactory", "RELOAD_IMPL=%d" % int(reload)) + k0[2:4] + (k0[4],)
            if kk == k0:
                cost = h2 * s2
                if best is None or cost < best[0]:
                    best = (cost, h2, s2, c["shape"][1])
    if best is None:
        _note(r, "shrink: no smaller rope shape keeps RELOAD_IMPL; unchanged")
        return
    _, h2, s2, ch = best
    _reshape(inp, [b, h2, s2, w])
    for t in (cos, sin):
        _reshape(t, [1, ch, s2, t["shape"][-1]])
    _set_single_mesh(r)
    _note(
        r,
        "shrink: input [%d,%d,%d,%d], cos/sin seq=%d (single device: sp_factor=1, kv_actual_global must be 0); "
        "RELOAD_IMPL evaluated on the 8x4 Quasar grid" % (b, h2, s2, w, s2),
    )


# ---- update_padded_kv_cache ------------------------------------------------------------------
def _key_upkv(r):
    cache = _tensor(r, "cache", 0)
    _tensor(r, "input", 1)
    has_meta = _is_t(_raw(r, "slot_idx", 2))  # trace-safe tensor form -> HasMeta CT (reader :216, writer :223)
    has_valid = _present(r, "valid_global", None)  # writer CT HasValid (:224)
    has_scaled = _present(r, "scales", None)
    has_rope = _present(r, "rope", None) and not has_scaled
    rope_mode = "scaled" if has_scaled else ("rope" if has_rope else "plain")
    window = _present(r, "input_rows", None) or (_val(r, "input_row_offset", None, default=0) or 0) != 0
    return (
        "MeshWorkloadFactory",
        "HasMeta" if has_meta else "scalar_slot",
        "HasValid" if has_valid else "no_valid",
        rope_mode,
        "cache_RM" if cache.get("layout") == "ROW_MAJOR" else "cache_TILE",
        "INPUT_ROW_STRIDE_T" if window else "full_input",  # define, update_padded_kv_cache_device_operation.cpp:854-858
        "cache_sharded" if _sharded(cache) else "cache_interleaved",  # TensorAccessorArgs CT (sharded accessor)
    )


def _shrink_upkv(r):
    cache = _tensor(r, "cache", 0)
    inp = _tensor(r, "input", 1)
    si = list(inp["shape"])
    si[-2] = 32
    _reshape(inp, si)
    sc = list(cache["shape"])
    sc[-2] = 64
    _reshape(cache, sc)
    if _sharded(cache) and cache["mem"].get("shard"):
        cache["mem"]["shard"]["grid"] = [[0, 0, 1, 0]]  # 2 DRAM banks (Quasar tt-sim has 2 DRAM channels)
    _set_single_mesh(r)
    _note(
        r,
        "shrink: input seq 32, cache seq 64 over 2 DRAM banks, 1x1 mesh (block-cyclic sp=1); kv_actual_global=0, "
        "slot_idx/layer_idx < cache dim0; tp_axis (if set) degenerates to tp_factor=1",
    )


# ---- moe_grouped_topk -------------------------------------------------------------------------
def _key_grouped_topk(r):
    _tensor(r, "scores", 0)
    n_groups = int(_val(r, "n_groups", 2, default=8))
    stable = bool(_val(r, "stable_sort", 8, default=False))
    score_func = str(_val(r, "score_func", 9, default="sigmoid"))
    wl = str(_val(r, "weights_layout", 13, default="TILE")).split(".")[-1]
    dump = _present(r, "biased_scores", 12)
    # moe_grouped_topk_program_factory.cpp:261-292,326; compute if constexpr (n_groups==1) :72;
    # moe_gate_common_compute.hpp:119-151 (score_func), :280-493 (stable_sort); writer :373-466
    return (
        "ProgramFactory",
        "grouped" if n_groups > 1 else "single_group",
        "stable" if stable else "unstable",
        score_func,
        "weights_RM" if wl == "ROW_MAJOR" else "weights_TILE",
        "dump_biased" if dump else "no_dump",
    )


def _shrink_grouped_topk(r):
    for nm, pos in (("scores", 0), ("bias", 1)):
        t = _tensor(r, nm, pos)
        s = list(t["shape"])
        s[-2] = 64  # 2 height tiles -> 2 cores (split_work_to_cores, program_factory.cpp:80-85)
        _reshape(t, s)
    _note(r, "shrink: 64 tokens (2 cores); experts / top-k kept (grouped path is validated for exactly 256/8/4/8)")


# ---- unified_routed_expert_moe ----------------------------------------------------------------
_ACT = {
    "silu": "Silu",
    "swiglu": "Silu",
    "swiglu_oai": "SwiGluOai",
    "swigluoai": "SwiGluOai",
    "situ": "SituGlu",
    "clamped": "ClampedSiluGlu",
}


def _key_urem(r):
    x = _tensor(r, "dispatched_buffer", 0)
    act = _val(r, "activation", None, default="Silu")
    a = str(act).split(".")[-1]
    low = a.lower().replace("-", "_").replace(" ", "")
    hits = [k for k in _ACT if k in low]
    if hits:  # longest match: "swigluoai" must not resolve to the "swiglu" (Silu) entry
        a = _ACT[max(hits, key=len)]
    g = _raw(r, "gate_projs", 4)
    gt = (g.get("v") or [None])[0] if isinstance(g, dict) and g.get("k") == "tlist" else g
    transposed = bool(isinstance(gt, dict) and gt.get("tile_transposed"))
    # unified_routed_expert_ffn_program_factory.cpp:1016-1236 (FUSE_BIAS, SWIGLU_OAI/SITU_GLU/CLAMPED_SILU_GLU,
    # OUT_ROW_MAJOR, WEIGHTS_TILE_TRANSPOSED); x_is_row_major selects tilize-once staging (:430-457)
    return (
        "UnifiedRoutedExpertFfnProgramFactory",
        "x_RM" if x.get("layout") == "ROW_MAJOR" else "x_TILE_bf8",
        a,
        "FUSE_BIAS" if _present(r, "gate_biases", None) else "no_bias",
        "OUT_ROW_MAJOR" if _val(r, "output_row_major", None, default=False) else "out_tile",
        "x_indexed" if _present(r, "x_row_index", None) else "x_dense",
        "WEIGHTS_TILE_TRANSPOSED" if transposed else "weights_normal",
    )


def _shrink_urem(r):
    _note(
        r,
        "shrink: not attempted (bf8-only fused expert FFN, unreachable on Quasar; shapes coupled to max_dispatched_tokens_per_expert)",
    )


# ---- dispatch / combine / dispatch_fabric2d --------------------------------------------------
def _ring_cls(r, axis, n, req):
    topo = _usable_topo(r, axis, n, req)
    return topo, _ccl._rclass(topo, n)


def _local_only(r, axis, group):
    m = _mesh(r)
    singleton = (m[0] * m[1] == 1) or (axis in (0, 1) and m[axis] == 1)
    return singleton and group == 1  # dispatch.cpp / combine.cpp singleton_domain && dispatch_group_size==1


def _key_dispatch(r):
    x = _tensor(r, "input_tensor", 0)
    axis = _val(r, "cluster_axis", None, default=None)
    group = int(_val(r, "dispatch_group_size", 4))
    req = _topo_req(r)
    n = _axis_n(r, axis)
    local = _local_only(r, axis, group)
    fdim = _fabric_dim(r)
    if local:
        topo, cls, sparse = "Linear", "local", False
    else:
        topo, cls = _ring_cls(r, axis, n, req)
        m = _mesh(r)
        wraps = topo in ("Ring", "Torus")
        hops = sum((d // 2 if wraps else max(d - 1, 0)) for d in m)
        sparse = fdim == "1D" and hops <= 16  # dispatch_program_factory.cpp:446-454
    return (
        "DispatchProgramFactory",
        "row_major" if x.get("layout") == "ROW_MAJOR" else "tile",  # ROW_MAJOR_INPUT define (:907) / compute untilize
        "local_only" if local else "fabric",
        cls,
        "AXIS" if axis is not None else "no_axis",
        "FABRIC_2D" if fdim == "2D" and not local else "fabric1d",
        "SPARSE_MCAST" if sparse else "no_sparse",
        "HAS_PADDING_CONFIG" if _present(r, "padding_config", None) else "no_pad",
        "FP8_SCALED" if _val(r, "fp8_scaled_input", None, default=False) else "no_fp8_scaled",
        "fp8_out" if _val(r, "fp8_output", None, default=False) else "bf16_out",
    )


def _key_combine(r):
    db = _tensor(r, "dispatched_buffer", 0)
    axis = _val(r, "cluster_axis", None, default=None)
    group = int(_val(r, "dispatch_group_size", None))
    req = _topo_req(r)
    n = _axis_n(r, axis)
    local = _local_only(r, axis, group)
    if local:
        cls = "local"
    else:
        _, cls = _ring_cls(r, axis, n, req)
    fdim = _fabric_dim(r)
    return (
        "CombineProgramFactory",
        "IS_TILE_LAYOUT=%d" % int(db.get("layout") == "TILE"),  # combine_program_factory.cpp:654,906,1005
        "local_only" if local else "fabric",
        cls,
        "AXIS" if axis is not None else "no_axis",
        "FABRIC_2D" if fdim == "2D" and not local else "fabric1d",
        "INIT_ZEROS=%d" % int(bool(_val(r, "init_zeros", None, default=True))),  # :653,918
        "fp8_combine" if _val(r, "use_fp8_combine", None, default=False) else "bf16",
    )


def _key_dispatch_fabric2d(r):
    _tensor(r, "input_tensor", 0)
    axis = int(_val(r, "cluster_axis", None, default=0))
    n = _axis_n(r, axis)
    if n < 4 or n % 2:
        return ("DispatchFabric2dProgramFactory", "INVALID: axis extent must be even and >= 4")
    return (
        "DispatchFabric2dProgramFactory",
        _ccl._rclass("Ring", n),
        "padding_config" if _present(r, "padding_config", None) else "no_pad",
    )


def _moe_shrink_mesh(r, keyfn):
    """Smallest axis extent with the same key; returns new n (dispatch_group_size follows)."""
    axis = _val(r, "cluster_axis", None, default=None)
    if axis not in (0, 1):
        return None
    n = _axis_n(r, axis)
    k0 = keyfn(r)
    for n2 in range(2, n + 1):
        rr = copy.deepcopy(r)
        _set_axis_mesh(rr, axis, n2, _ccl._wires(r, axis, n2))
        if keyfn(rr) == k0:
            _set_axis_mesh(r, axis, n2, _ccl._wires(r, axis, n2))
            return n2
    return n


def _moe_sizes(r, n2):
    epc = int(_val(r, "experts_per_chip", None))
    k = int(_val(r, "num_experts_per_tok", None))
    seq = 32
    buf = _rup(seq * n2 * min(k, epc) + 32 * epc, 32)
    return epc, k, seq, buf


def _resize_routing(r, names, e_old, e_new):
    """Resolved per-expert routing vectors ([..., E] or [..., E + 1] with a sentinel column) follow E."""
    for name in names:
        try:
            t = _tensor(r, name, None, need=False)
        except _Unresolved:
            continue
        if t is not None and t["shape"] and t["shape"][-1] in (e_old, e_old + 1):
            t["shape"][-1] = e_new + (t["shape"][-1] - e_old)


def _shrink_dispatch(r):
    if _key_dispatch(r)[2] == "local_only":
        n2 = 1
    else:
        n2 = _moe_shrink_mesh(r, _key_dispatch)
    epc, k, seq, buf = _moe_sizes(r, n2)
    x = _tensor(r, "input_tensor", 0)
    _reshape(x, [1, seq, 64])
    idx = _tensor(r, "indices_tensor", 1)
    _reshape(idx, [1, seq, idx["shape"][-1]])
    _resize_routing(
        r, ("expert_offsets_tensor", "expert_dispatch_table_tensor"), int(_val(r, "num_routed_experts", None)), epc * n2
    )
    _setv(r, "dispatch_group_size", None, n2)
    _setv(r, "num_routed_experts", None, epc * n2)
    _setv(r, "max_dispatch_buffer_token_size", None, buf)
    if _present(r, "num_links", None):
        _setv(r, "num_links", None, 1)
    if r.get("ccl"):
        r["ccl"]["num_links"] = 1
    _note(
        r,
        "shrink: %d tokens/chip, hidden 64, dispatch_group_size=%d (= axis extent), num_routed_experts=%d "
        "(experts_per_chip=%d x group; one dispatch group), top-k=%d kept, buffer %d rows. Tests must draw "
        "expert indices < %d; offsets/dispatch table from offset_cumsum / setup for this E"
        % (seq, n2, epc * n2, epc, k, buf, epc * n2),
    )


def _shrink_combine(r):
    if _key_combine(r)[2] == "local_only":
        n2 = 1
    else:
        n2 = _moe_shrink_mesh(r, _key_combine)
    epc, k, seq, buf = _moe_sizes(r, n2)
    db = _tensor(r, "dispatched_buffer", 0)
    s = list(db["shape"])
    s[-2], s[-1] = buf, 64
    _reshape(db, s)
    for name, pos in (("expert_token_counts", 2), ("expert_region_offsets", 3)):  # resolved [1, E] vectors follow E
        ct = _tensor(r, name, pos, need=False)
        if ct is not None and ct["shape"]:
            ct["shape"][-1] = epc * n2
    md = _tensor(r, "metadata", 1, need=False)
    if md is not None:
        s = list(md["shape"])
        s[-2] = buf
        _reshape(md, s)
    _setv(r, "dispatch_group_size", None, n2)
    _setv(r, "seq_len_per_chip", None, seq)
    if _present(r, "num_links", None):
        _setv(r, "num_links", None, 1)
    if r.get("ccl"):
        r["ccl"]["num_links"] = 1
    _note(
        r,
        "shrink: buffer %d rows x 64, seq_len_per_chip=%d, dispatch_group_size=%d, experts_per_chip=%d, top-k=%d kept; "
        "num_routed_experts=%d -> expert indices < %d" % (buf, seq, n2, epc, k, epc * n2, epc * n2),
    )


def _shrink_dispatch_fabric2d(r):
    axis = int(_val(r, "cluster_axis", None, default=0))
    _set_axis_mesh(r, axis, 4, True)
    _note(r, "shrink: mesh -> 4 devices on a wrap-wired ring (minimum: even, >= 4, Ring/Torus fabric)")


# ---- deepseek_moe_gate ---------------------------------------------------------------------------
_GATE_T = [
    ("input_tensor", 0),
    ("bias_tensor", None),
    ("input_indices_tensor", None),
    ("output_tensor", None),
    ("output_indices_tensor", None),
]


def _key_moe_gate(r):
    _tensor(r, "input_tensor", 0)
    # one KernelSpec program (deepseek_moe_gate_program_descriptor_builder.cpp:123-231); enable_sigmoid named CT
    return (
        "DeepseekMoeGateProgramFactory",
        "sigmoid" if _val(r, "enable_sigmoid", None, default=True) else "no_sigmoid",
    )


def _shrink_moe_gate(r):
    for nm, pos in _GATE_T:
        t = _tensor(r, nm, pos)
        s = list(t["shape"])
        s[0] = min(s[0], 2)  # one [32,32] shard per token per core -> <= 2 cores
        _reshape(t, s)
        if t["mem"].get("shard"):
            t["mem"]["shard"]["grid"] = [[0, 0, s[0] - 1, 0]]
    _note(r, "shrink: batch 2 -> 2 cores (one [32,32] shard each)")


# ---- deepseek_moe_post_combine_tilize --------------------------------------------------------
def _key_pct(r):
    _tensor(r, "input_tensor", 0)
    # single KernelSpec program; shard orientation only reorders cores (program_factory.cpp:169-171)
    return ("DeepseekMoEPostCombineTilizeProgramFactory",)


def _shrink_pct(r):
    t = _tensor(r, "input_tensor", 0)
    m = _raw(r, "output_memory_config", 1)
    sw = 32
    _reshape(t, [1, 1, 32, 2 * sw])
    if isinstance(m, dict) and m.get("shard"):
        m["shard"]["shape"] = [32, sw]
        m["shard"]["grid"] = [[0, 0, 1, 0]]
    _note(r, "shrink: [1,1,32,64] -> 2 output shards [32,32] on 2 cores")


# ---- moe_gpt ------------------------------------------------------------------------------------
def _key_moe_gpt(r):
    _tensor(r, "input_tensor", 0)
    return ("MoEGPTMeshWorkloadFactory", "TILIZE_FUSED")  # moe_gpt_device_operation.cpp:15; program_factory.cpp:240


def _shrink_moe_gpt(r):
    # expert_indices / expert_scores live on all_to_all_dispatch_metadata's single drain core (default (0,0),
    # all_to_all_dispatch_metadata_device_operation.cpp:181-194); the tilize reader reads them from wherever the
    # shard sits (moe_gpt_device_operation.cpp:95-106). Galaxy recorded (6,9): move them to (0,0).
    for name in ("expert_indices", "expert_scores"):
        t = r["kwargs"].get(name)
        sh = ((t or {}).get("mem") or {}).get("shard") if isinstance(t, dict) else None
        if isinstance(sh, dict) and isinstance(sh.get("grid"), list) and len(sh["grid"]) == 1:
            x0, y0, x1, y1 = sh["grid"][0]
            if x0 == x1 and y0 == y1 and (x0 >= 8 or y0 >= 4):
                sh["grid"] = [[0, 0, 0, 0]]
    # The weight shards were recorded as a prose grid ("12 DRAM-bank-adjacent cores"); make it the explicit bank range
    # (one slab per bank, dim0 == #banks) so the runtime capacity-checks it against the device's DRAM banks instead of
    # failing to parse it. The 12-bank layout is hard-coded (tiles_per_core_table[12], program_factory.cpp:377).
    for name in ("w0_w1_tensor", "w2_tensor"):
        t = r["kwargs"].get(name)
        sh = ((t or {}).get("mem") or {}).get("shard") if isinstance(t, dict) else None
        if isinstance(sh, dict) and isinstance(sh.get("grid"), str) and isinstance((t.get("shape") or [None])[0], int):
            sh["grid"] = [[0, 0, t["shape"][0] - 1, 0]]
    # experts_per_device (w dim 2) is only a loop count / array size (dm0.cpp:174-259 num_experts CT arg;
    # tilize_reader/writer experts_per_device = mapping experts / num_devices): 4 -> 1 per device, so the mapping's
    # expert count becomes num_devices * 1 (indices are generated < 16, still in range). Everything else is
    # hard-coded in the kernels: NUM_CORES=12 slabs, K_TILES=90 (+1 bias tile = 2912 rows), 4*TILE width and the
    # per-core group tables (moe_gpt_ring_common.h:28-131), so w dims 0/3/4/5 stay.
    w01 = r["kwargs"].get("w0_w1_tensor")
    w2 = r["kwargs"].get("w2_tensor")
    mp = r["kwargs"].get("expert_mapping")
    if (
        all(_is_t(t) and len(t["shape"]) == 6 for t in (w01, w2))
        and w01["shape"][2] > 1
        and w2["shape"][2] == w01["shape"][2]
    ):
        e = w01["shape"][2]
        for t in (w01, w2):
            t["shape"][2] = 1
            sh = (t.get("mem") or {}).get("shard")
            if isinstance(sh, dict) and isinstance(sh.get("shape"), list) and sh["shape"][0] % e == 0:
                sh["shape"][0] //= e
        if _is_t(mp) and len(mp["shape"]) == 2 and mp["shape"][1] == mp["shape"][0] * e:
            mp["shape"][1] = mp["shape"][0]
        _note(r, f"shrink: experts_per_device {e} -> 1 (w0_w1/w2 dim 2, expert_mapping experts = num_devices)")
    # The mesh only enters as numbers: num_devices = mapping experts / experts_per_device, the device's mapping page
    # is its linearized coordinate, and mesh rows/cols are named CT args (program_factory.cpp:475-486, 820-824);
    # moe_gpt itself moves no data between devices. So 2 devices along the cluster axis keep the kernels.
    m = list((r.get("mesh") or {}).get("shape") or [1, 1])
    if m[0] * m[1] > 2 and _is_t(mp) and len(mp["shape"]) == 2 and _is_t(w01) and w01["shape"][2] == 1:
        r["mesh"]["shape"] = [1, 2]
        mp["shape"] = [2, 2]
        if "cluster_axis" in r["kwargs"]:
            r["kwargs"]["cluster_axis"] = {"k": "lit", "v": 1}
        if r.get("ccl") is not None:
            r["ccl"].update(cluster_axis=1, ring_size=2)
        _note(r, f"shrink: mesh {m} -> [1, 2] (expert_mapping [2, 2]: one expert per device)")
    _note(
        r,
        "shrink: cannot fit 8x4 device -- needs one DRAM bank per weight slab (12 on WH) | "
        "shrink: cannot shrink -- weights are packed one slab per DRAM-bank matmul core (w0_w1 dim0 == #DRAM banks: "
        "12 WH / 8 BH; validate moe_gpt_device_operation.cpp:28-48), shapes come from create_fused_moe_gpt_config, "
        "and the w0 CB is hard-coded Bfp4_b (program_factory.cpp:94): BFLOAT16 weights here are a placeholder",
    )


# ---- topk_router_gpt ----------------------------------------------------------------------------
def _arch(r):
    sk = [str(s) for s in (r.get("mesh") or {}).get("skus") or []]
    if any("qsr" in s or "quasar" in s for s in sk):
        return "QUASAR"
    if sk and all(s.startswith("bh") for s in sk):
        return "BLACKHOLE"
    return "WORMHOLE_B0"


def _key_topk_router(r):
    _tensor(r, "input_tensor", 0)
    banks = {"WORMHOLE_B0": 12, "BLACKHOLE": 8, "QUASAR": 2}[_arch(r)]
    if banks < 8:
        return ("TopkRouterGptProgramFactory", "FATAL: needs >= 8 DRAM-aligned cores")
    # cores_per_group = 3 (2 senders) if >= 12 DRAM-aligned workers else 2 (program_factory.cpp:95-106)
    return ("TopkRouterGptProgramFactory", "cores_per_group=%d" % (3 if banks >= 12 else 2))


def _shrink_topk_router(r):
    _note(
        r,
        "shrink: shapes kept (B<=32 is one tile row; num_experts must be 128; hidden K-split across DRAM-bank senders "
        "not reduced); always uses 8 (BH) / 12 (WH) DRAM-bank cores",
    )


# ---- moe_routing_remap ------------------------------------------------------------------------
def _key_remap(r):
    _tensor(r, "routing_weights_tensor", 0)
    return ("SingleCore",)  # moe_routing_remap_program_factory.cpp:51 (core (0,0))


def _shrink_remap(r):
    t = _tensor(r, "routing_weights_tensor", 0)
    nz = int(_val(r, "non_zero_weight_size", 1))
    _reshape(t, [1, max(32, nz)])
    _setv(r, "expert_parallel_size", 2, 1)
    _set_single_mesh(r)
    _note(
        r,
        "shrink: 1x1 mesh -> expert_parallel_size=1 (must equal cluster-axis extent, validate :65-70); E=%d"
        % max(32, nz),
    )


# ---- dram_prefetcher --------------------------------------------------------------------------
def _key_prefetcher(r):
    tl = _raw(r, "tensors", 0)
    if not (isinstance(tl, dict) and tl.get("k") == "tlist"):
        raise _Unresolved("tensors")
    pipes = _present(r, "prefetcher_pipes", None)
    perf = bool(_val(r, "enable_performance_mode", None, default=False))
    # select_program_factory: dram_prefetcher_device_operation.cpp:14-20; perf -> skip_ptr_update CT (writer_l1.cpp:74)
    return ("DramPrefetcherPipeSpecFactory" if pipes else "DramPrefetcherProgramFactory", "perf" if perf else "counted")


def _shrink_prefetcher(r):
    tl = _raw(r, "tensors", 0)["v"]
    w, addr = tl[:-1], tl[-1]
    for t in w:
        _reshape(t, [1, 1, 64, 64])
        t["mem"] = {
            "layout": "WIDTH_SHARDED",
            "buffer": "DRAM",
            "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 64], "orientation": "ROW_MAJOR"},
        }
    _setv(r, "num_layers", 1, 1)
    _reshape(addr, [1, len(w)])
    addr["mem"] = {
        "layout": "HEIGHT_SHARDED",
        "buffer": "L1",
        "shard": {"grid": [[0, 0, 0, 0]], "shape": [1, len(w)], "orientation": "ROW_MAJOR"},
    }
    pipes = _present(r, "prefetcher_pipes", None)
    r["prefetch_setup"] = {
        "num_dram_banks": 1,
        "sender_cores": [[1, 0]],
        "receiver_cores_per_sender": [[[0, 0]]],
        "global_cb_size_bytes": None if pipes else 32768,  # >= 3 staging blocks x 8 KB block (program_factory.hpp:80)
        "sub_devices": "prefetcher=[sender], worker=[receivers]; set_sub_device_stall_group([worker]) after the call",
    }
    _note(
        r,
        "shrink: 1 DRAM bank (1 reader), weights [64,64] WIDTH_SHARDED DRAM, addrs [1,%d] HEIGHT_SHARDED L1 on the "
        "sender core, 1 layer, 1 receiver; see record['prefetch_setup'] (global CB / pipes + sub-devices) and moe.md"
        % len(w),
    )


# ---- manual_seed --------------------------------------------------------------------------------
def _key_manual_seed(r):
    seeds = _raw(r, "seeds", 0)
    uids = _raw(r, "user_ids", 1)
    if _is_expr(seeds) or _is_expr(uids):
        raise _Unresolved("seeds/user_ids")
    st = _is_t(seeds)
    ut = _is_t(uids)
    us = uids is not None and not ut and not (isinstance(uids, dict) and uids.get("v") is None)
    # select_program_factory, manual_seed_operation.cpp:22-48
    if not st and not us and not ut:
        return ("ManualSeedSingleSeedToAllCoresProgramFactory",)
    if not st and us:
        return ("ManualSeedSingleSeedSingleCoreProgramFactory",)
    if not st and ut:
        return ("ManualSeedSingleSeedSetCoresProgramFactory",)
    if st and ut:
        return ("ManualSeedSetSeedsSetCoresProgramFactory",)
    return ("ManualSeedSingleSeedToAllCoresProgramFactory", "fallback")


def _shrink_manual_seed(r):
    for nm, pos in (("seeds", 0), ("user_ids", 1)):
        v = _raw(r, nm, pos)
        if _is_t(v):
            _reshape(v, [2])
    r.setdefault("kwargs", {})["sub_core_grids"] = {"k": "lit", "v": [[0, 0, 1, 0]]}
    _set_single_mesh(r)
    _note(r, "shrink: 2 users -> cores 0,1 via sub_core_grids [[0,0,1,0]]; user ids must be < 2")


# ============================================================================================
# dispatch tables
# ============================================================================================
_KEYS = {
    "extract": _key_extract,
    "insert": _key_insert,
    "masked_bincount": _key_masked_bincount,
    "mhc_split_sinkhorn": _key_mhc,
    "offset_cumsum": _key_offset_cumsum,
    "post_combine_reduce": _key_post_combine_reduce,
    "rotary_embedding_indexed": _key_rope_indexed,
    "update_padded_kv_cache": _key_upkv,
    "moe_grouped_topk": _key_grouped_topk,
    "unified_routed_expert_moe": _key_urem,
    "dispatch": _key_dispatch,
    "combine": _key_combine,
    "dispatch_fabric2d": _key_dispatch_fabric2d,
    "ttnn.experimental.deepseek.moe.deepseek_moe_gate": _key_moe_gate,
    "ttnn.experimental.deepseek_moe_post_combine_tilize": _key_pct,
    "ttnn.experimental.moe_gpt": _key_moe_gpt,
    "ttnn.experimental.topk_router_gpt": _key_topk_router,
    "ttnn.moe_routing_remap": _key_remap,
    "ttnn.dram_prefetcher": _key_prefetcher,
    "ttnn.manual_seed": _key_manual_seed,
}
_SHRINK = {
    "extract": _shrink_extract,
    "insert": _shrink_insert,
    "masked_bincount": _shrink_masked_bincount,
    "mhc_split_sinkhorn": _shrink_mhc,
    "offset_cumsum": _shrink_offset_cumsum,
    "post_combine_reduce": _shrink_post_combine_reduce,
    "rotary_embedding_indexed": _shrink_rope_indexed,
    "update_padded_kv_cache": _shrink_upkv,
    "moe_grouped_topk": _shrink_grouped_topk,
    "unified_routed_expert_moe": _shrink_urem,
    "dispatch": _shrink_dispatch,
    "combine": _shrink_combine,
    "dispatch_fabric2d": _shrink_dispatch_fabric2d,
    "ttnn.experimental.deepseek.moe.deepseek_moe_gate": _shrink_moe_gate,
    "ttnn.experimental.deepseek_moe_post_combine_tilize": _shrink_pct,
    "ttnn.experimental.moe_gpt": _shrink_moe_gpt,
    "ttnn.experimental.topk_router_gpt": _shrink_topk_router,
    "ttnn.moe_routing_remap": _shrink_remap,
    "ttnn.dram_prefetcher": _shrink_prefetcher,
    "ttnn.manual_seed": _shrink_manual_seed,
}

# per-device ops: the shrunk case runs on a 1x1 mesh
_SINGLE_DEVICE = {
    "extract",
    "insert",
    "masked_bincount",
    "mhc_split_sinkhorn",
    "post_combine_reduce",
    "moe_grouped_topk",
    "ttnn.experimental.deepseek.moe.deepseek_moe_gate",
    "ttnn.experimental.deepseek_moe_post_combine_tilize",
    "ttnn.experimental.topk_router_gpt",
    "ttnn.dram_prefetcher",
}


def kernel_key(record) -> tuple:
    op = record.get("op")
    s = _short(op)
    fn = _KEYS.get(s)
    if fn is None:
        return ("UNKNOWN_OP", op)
    try:
        return fn(record)
    except _Unresolved as e:
        return (UNRESOLVED, op, str(e))
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, AttributeError) as e:
        return (UNRESOLVED, op, "%s: %s" % (type(e).__name__, e))


def shrink(record) -> dict:
    r = copy.deepcopy(record)
    r.setdefault("kwargs", {})
    r.setdefault("args", [])
    s = _short(r.get("op"))
    k0 = kernel_key(record)
    status = quasar_status(r.get("op"))
    if k0[0] in (UNRESOLVED, "UNKNOWN_OP"):
        _debfp(r, "bfp unsupported on Quasar; record unresolved, shapes unchanged")
        _note(r, "shrink: unresolved (%s); unchanged" % (k0[2] if len(k0) > 2 else k0[0]))
        r["quasar_status"] = status
        return r
    try:
        _SHRINK[s](r)
        if s in _SINGLE_DEVICE:
            _set_single_mesh(r)
    except (_Unresolved, KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, AttributeError) as e:
        r = copy.deepcopy(record)
        _note(r, "shrink failed (%s: %s); unchanged" % (type(e).__name__, e))
    k1 = kernel_key(r)
    if k1 != k0:
        r = copy.deepcopy(record)
        _note(r, "shrink: key changed %r -> %r; unchanged" % (k0, k1))
    _debfp(r, "Quasar has no block-float; validate accepts BFLOAT16, not MX")
    k2 = kernel_key(r)
    if k2 != k0:
        r["key_changed_by_dtype"] = True
        _note(r, "bfp-only path unreachable on Quasar: key %r -> %r" % (k0, k2))
    r["quasar_status"] = status
    return r


# ============================================================================================
# self-check
# ============================================================================================
if __name__ == "__main__":
    import glob
    import json

    def lit(v):
        return {"k": "lit", "v": v}

    def ex(v):
        return {"k": "expr", "v": v}

    def hs(grid, shape, buf="L1"):
        return {
            "layout": "HEIGHT_SHARDED",
            "buffer": buf,
            "shard": {"grid": grid, "shape": shape, "orientation": "ROW_MAJOR"},
        }

    def rec(op, args=(), kwargs=None, mesh=(1, 1), skus=("wh_galaxy",), ccl=None):
        r = {
            "op": op,
            "args": list(args),
            "kwargs": dict(kwargs or {}),
            "mesh": {"shape": list(mesh), "skus": list(skus)},
        }
        if ccl:
            r["ccl"] = dict(ccl)
            r["multi_device"] = True
        return r

    recs = []
    # ---- extract / insert (gpt-oss 8288x2880 bf8, deepseek 7x7168, qwen-moe, minimax) ----
    for rows, hid, dt, le in [
        (8288, 2880, "BFLOAT8_B", 0),
        (8288, 2880, "BFLOAT8_B", 3),
        (4192, 6144, "BFLOAT8_B", 1),
        (16416, 7168, "BFLOAT16", 0),
        (2080, 2048, "BFLOAT8_B", 7),
        (1056, 4096, "BFLOAT16", 2),
    ]:
        recs.append(
            rec(
                _DP + "extract",
                [_T([rows, hid], dt), ex("start"), ex("counts"), ex("table")],
                {"local_expert_id": lit(le), "max_dispatched_tokens_per_expert": lit(1024)},
            )
        )
        recs.append(
            rec(
                _QDP + "insert",
                [_T([rows, hid], dt), _T([1024, hid], dt), ex("start"), ex("counts"), ex("table")],
                {"local_expert_id": lit(le)},
            )
        )
    # ---- masked_bincount ----
    for t, k in [(1024, 4), (128, 4), (256, 8), (4096, 8), (512, 6), (64, 2)]:
        recs.append(
            rec(_DP + "masked_bincount", [_T([t, k], "UINT16"), _T([1, 128], "INT32", "ROW_MAJOR"), lit(128), lit(k)])
        )
    # ---- mhc_split_sinkhorn (GLM 2048/8192 buckets; sharded variant) ----
    for T, sh in [(64, False), (256, False), (2048, False), (32, False), (256, True), (64, True)]:
        mem = hs([[0, 0, 7, 0]], [32, 32]) if sh else None
        recs.append(
            rec(
                _DP + "mhc_split_sinkhorn",
                [_T([1, 1, T, 24], "FLOAT32", mem=mem), _T([1, 1, 1, 24], "FLOAT32"), lit(4), lit(20), ex("hc_eps")],
            )
        )
    # ---- post_combine_reduce ----
    for T, E, H, idx, per_tok in [
        (1024, 4, 2880, False, False),
        (128, 8, 7168, True, False),
        (2048, 4, 2880, False, True),
        (64, 8, 6144, True, True),
        (4096, 4, 2048, False, False),
        (256, 6, 4096, True, False),
    ]:
        w = _T([1, 1, T, E], "BFLOAT16", "ROW_MAJOR") if per_tok else _T([1, 1, T, E, 1], "BFLOAT16", "ROW_MAJOR")
        kw = {"expert_dim": lit(3)}
        if idx:
            kw["indices"] = _T([1, T, 8], "UINT16", "ROW_MAJOR")
            kw["expert_dispatch_table"] = _T([1, 256], "INT32", "ROW_MAJOR")
        recs.append(rec(_DP + "post_combine_reduce", [_T([1, 1, T, E, H], "BFLOAT16", "ROW_MAJOR"), w], kw))
    # ---- rotary_embedding_indexed ----
    for inp, cs, meta in [
        ([1, 16, 128, 64], 1536, False),
        ([1, 1, 128, 64], 1536, False),
        ([1, 16, 128, 64], 128, True),
        ([1, 1, 128, 64], 128, True),
        ([1, 64, 1024, 64], 4096, False),
        ([1, 8, 32, 128], 256, False),
    ]:
        kw = {"cluster_axis": lit(0)}
        kw["kv_actual_global"] = _T([1, 1, 1, 1], "UINT32", "ROW_MAJOR") if meta else lit(0)
        recs.append(
            rec(
                _DP + "rotary_embedding_indexed",
                [_T(inp), _T([1, 1, cs, inp[-1]]), _T([1, 1, cs, inp[-1]]), _T([1, 1, 32, 32])],
                kw,
                mesh=(8, 4),
                skus=("bh_galaxy",),
            )
        )
    # ---- update_padded_kv_cache ----
    nd = {
        "layout": "ND_SHARDED",
        "buffer": "DRAM",
        "shard": {"grid": [[0, 0, 7, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
    }
    for L, C, S, dt, meta, tp in [
        (1, 1280, 640, "BFLOAT8_B", False, None),
        (4, 2560, 640, "BFLOAT16", False, None),
        (2, 3840, 640, "BFLOAT8_B", False, 1),
        (4, 64, 32, "BFLOAT8_B", True, None),
        (4, 1280, 640, "BFLOAT8_B", True, None),
        (1, 384, 128, "BFLOAT16", False, 1),
    ]:
        kw = {"layer_idx": lit(0), "num_layers": lit(L), "cluster_axis": lit(0), "tp_axis": lit(tp)}
        if meta:
            kw["slot_idx"] = _T([1, 1, 1, 1], "UINT32", "ROW_MAJOR")
            kw["kv_actual_global"] = _T([1, 1, 1, 1], "UINT32", "ROW_MAJOR")
        else:
            kw["slot_idx"], kw["kv_actual_global"] = lit(0), lit(0)
        recs.append(
            rec(
                _DP + "update_padded_kv_cache",
                [_T([L, 1, C, 128], dt, mem=nd), _T([1, 1, S, 128], dt)],
                kw,
                mesh=(8, 4),
                skus=("bh_galaxy",),
            )
        )
    # ---- moe_grouped_topk ----
    for T, E, ng, st, kk in [
        (128, 128, 1, True, 4),
        (1024, 256, 8, False, 8),
        (2048, 256, 8, True, 8),
        (64, 384, 1, False, 8),
        (4096, 128, 1, True, 4),
        (256, 256, 8, False, 8),
    ]:
        recs.append(
            rec(
                _DP + "moe_grouped_topk",
                [_T([T, E], "FLOAT32", mem=_L1), _T([T, E], "FLOAT32")],
                {
                    "n_groups": lit(ng),
                    "summed_experts_per_group": lit(2 if ng > 1 else 1),
                    "topk_groups": lit(4 if ng > 1 else 1),
                    "n_activated_experts": lit(kk),
                    "stable_sort": lit(st),
                },
            )
        )
    # ---- dispatch / combine (gpt-oss galaxy 4x8 axis0 Linear; minimax 8x4; QB2 1x4 ring; local) ----
    for mesh, axis, layout, sku, topo, toks, hid in [
        ((4, 8), 0, "ROW_MAJOR", "wh_galaxy_perf", "Linear", 1024, 2880),
        ((8, 4), 0, "TILE", "bh_galaxy", "Linear", 128, 6144),
        ((1, 4), 1, "ROW_MAJOR", "bh_quietbox_2", "Ring", 512, 2880),
        ((2, 4), 0, "TILE", "wh_llmbox", "Linear", 256, 7168),
        ((8, 4), 0, "TILE", "bh_galaxy", "Ring", 128, 6144),
        ((1, 1), 0, "ROW_MAJOR", "wh_n150", "Linear", 128, 2880),
    ]:
        n = mesh[axis]
        cc = {"cluster_axis": axis, "topology": topo, "num_links": 2, "ring_size": n}
        kw = {
            "input_tensor": _T([1, toks, hid], "BFLOAT16", layout),
            "indices_tensor": _T([1, toks, 4], "UINT16", "ROW_MAJOR"),
            "expert_offsets_tensor": ex("offs"),
            "expert_dispatch_table_tensor": ex("table"),
            "dispatch_group_size": lit(n),
            "experts_per_chip": lit(4),
            "num_routed_experts": lit(4 * mesh[0] * mesh[1]),
            "num_experts_per_tok": lit(4),
            "metadata_len": lit(3),
            "max_dispatch_buffer_token_size": lit(8288),
            "cluster_axis": lit(axis),
            "num_links": lit(2),
            "topology": lit(topo),
        }
        recs.append(rec(_DP + "dispatch", [], kw, mesh=mesh, skus=(sku,), ccl=cc))
        ckw = {
            "dispatch_group_size": lit(n),
            "experts_per_chip": lit(4),
            "num_experts_per_tok": lit(4),
            "seq_len_per_chip": lit(toks),
            "cluster_axis": lit(axis),
            "num_links": lit(2),
            "topology": lit(topo),
            "init_zeros": lit(True),
        }
        recs.append(
            rec(
                _DP + "combine",
                [
                    _T([1, 1, 8288, hid], "BFLOAT16", layout),
                    _T([1, 1, 8288, 3], "INT32", "ROW_MAJOR"),
                    ex("counts"),
                    ex("offs"),
                ],
                ckw,
                mesh=mesh,
                skus=(sku,),
                ccl=cc,
            )
        )
    # ---- offset_cumsum ----
    for mesh, axis, sku in [
        ((4, 8), 0, "wh_galaxy_perf"),
        ((8, 4), 0, "bh_galaxy"),
        ((1, 4), 1, "bh_quietbox_2"),
        ((2, 4), 1, "wh_llmbox"),
        ((1, 8), 1, "wh_llmbox"),
        ((4, 1), 0, "bh_quietbox_2"),
    ]:
        recs.append(
            rec(
                _DP + "offset_cumsum",
                [ex("expert histogram [1,128] uint32")],
                {
                    "cluster_axis": lit(axis),
                    "num_links": lit(2),
                    "experts_per_chip": lit(4),
                    "memory_config": {"k": "mem", **_DRAM},
                },
                mesh=mesh,
                skus=(sku,),
                ccl={"cluster_axis": axis, "num_links": 2, "ring_size": mesh[axis]},
            )
        )
    # ---- deepseek_moe_gate ----
    for B, sig in [(32, True), (8, True), (64, True), (16, False), (1, True), (70, True)]:
        g = [[0, 0, 6, 9]]
        kw = {
            "bias_tensor": _T([B, 16, 16], mem=hs(g, [32, 32])),
            "input_indices_tensor": _T([B, 16, 16], "UINT16", mem=hs(g, [32, 32])),
            "output_tensor": _T([B, 32, 32], layout="ROW_MAJOR", mem=hs(g, [32, 32])),
            "output_indices_tensor": _T([B, 32, 32], "UINT16", "ROW_MAJOR", hs(g, [32, 32])),
            "eps": lit(1e-20),
            "scaling_factor": lit(2.5),
            "enable_sigmoid": lit(sig),
        }
        recs.append(rec("ttnn.experimental.deepseek.moe.deepseek_moe_gate", [_T([B, 16, 16], mem=hs(g, [32, 32]))], kw))
    # ---- post_combine_tilize (all 8 deepseek records collapse) ----
    for shp, sw, o in [
        ([1, 1, 64, 128], 64, "ROW_MAJOR"),
        ([1, 1, 64, 128], 64, "COL_MAJOR"),
        ([1, 1, 128, 128], 64, "ROW_MAJOR"),
        ([1, 1, 64, 256], 64, "COL_MAJOR"),
        ([8, 1, 32, 1024], 256, "ROW_MAJOR"),
        ([8, 1, 32, 1024], 256, "COL_MAJOR"),
    ]:
        m = {
            "k": "mem",
            "layout": "ND_SHARDED",
            "buffer": "L1",
            "shard": {"grid": [[0, 0, 3, 7]], "shape": [32, sw], "orientation": o},
        }
        recs.append(
            rec(
                "ttnn.experimental.deepseek_moe_post_combine_tilize",
                [_T(shp, layout="ROW_MAJOR")],
                {"output_memory_config": m},
            )
        )
    # ---- topk_router_gpt / moe_routing_remap / manual_seed / dram_prefetcher / moe_gpt ----
    for sku, mem in [
        ("wh_galaxy", _DRAM),
        ("wh_galaxy", _L1),
        ("bh_galaxy", _DRAM),
        ("bh_p150", _L1),
        ("wh_n150", _DRAM),
        ("wh_llmbox", _DRAM),
    ]:
        recs.append(
            rec(
                "ttnn.experimental.topk_router_gpt",
                [_T([32, 2880], mem=mem)],
                {"weight_tensor": _T([2880, 128]), "bias_tensor": _T([32, 128]), "k": lit(4), "num_experts": lit(128)},
                skus=(sku,),
            )
        )
    for E, nz, ep, mesh in [
        (128, 4, 4, (4, 8)),
        (128, 4, 4, (4, 1)),
        (64, 8, 8, (8, 4)),
        (256, 8, 8, (8, 4)),
        (32, 2, 2, (2, 4)),
        (128, 4, 1, (1, 8)),
    ]:
        recs.append(
            rec("ttnn.moe_routing_remap", [_T([1, E], layout="ROW_MAJOR"), lit(nz), lit(ep), lit(0)], mesh=mesh)
        )
    for kw in [
        {
            "seeds": _T([32], "UINT32", "ROW_MAJOR"),
            "user_ids": _T([32], "UINT32", "ROW_MAJOR"),
            "sub_core_grids": lit(None),
        },
        {
            "seeds": _T([32], "UINT32", "ROW_MAJOR"),
            "user_ids": _T([32], "UINT32", "ROW_MAJOR"),
            "sub_core_grids": lit([[0, 0, 7, 3]]),
        },
        {"seeds": lit(42), "sub_core_grids": lit(None)},
        {"seeds": lit(42), "user_ids": lit(3)},
        {"seeds": lit(42), "user_ids": _T([8], "UINT32", "ROW_MAJOR")},
        {"seeds": _T([16], "UINT32", "ROW_MAJOR"), "user_ids": _T([16], "UINT32", "ROW_MAJOR")},
    ]:
        recs.append(rec("ttnn.manual_seed", [], kw))
    ws = {
        "layout": "WIDTH_SHARDED",
        "buffer": "DRAM",
        "shard": {"grid": [[0, 0, 11, 0]], "shape": [2048, 128], "orientation": "ROW_MAJOR"},
    }
    for dts, L, perf in [
        (["BFLOAT8_B", "BFLOAT8_B", "BFLOAT4_B"], 80, False),
        (["BFLOAT4_B"], 1, False),
        (["BFLOAT16", "BFLOAT16"], 64, False),
        (["BFLOAT8_B"], 1, True),
        (["BFLOAT16"], 1, False),
        (["BFLOAT8_B", "BFLOAT16"], 2, True),
    ]:
        tl = [_T([1, 1, 2048, 1536], d, mem=ws) for d in dts] + [
            _T([12, len(dts) * L], "UINT32", "ROW_MAJOR", hs([[0, 0, 0, 0]], [1, len(dts) * L]))
        ]
        recs.append(
            rec(
                "ttnn.dram_prefetcher",
                [{"k": "tlist", "v": tl}],
                {"num_layers": lit(L), "global_cb": lit("GlobalCircularBuffer"), "enable_performance_mode": lit(perf)},
                mesh=(8, 4),
            )
        )
    recs.append(
        rec(
            "ttnn.experimental.moe_gpt",
            [_T([128, 2880], layout="ROW_MAJOR", mem=_L1)],
            {"w0_w1_tensor": _T([12, 1, 4, 4, 2912, 128], "BFLOAT4_B"), "cluster_axis": lit(0)},
            mesh=(4, 8),
        )
    )
    # ---- unresolved forms must not crash ----
    recs.append(
        rec(_DP + "dispatch_fabric2d", [ex("x, weights, indices, offsets")], mesh=(4, 1), skus=("bh_quietbox_2",))
    )
    recs.append(
        rec(
            _DP + "unified_routed_expert_moe",
            [ex("buf"), ex("o"), ex("c"), ex("t"), _T([4, 6144, 3072], "BFLOAT8_B")],
            {"activation": ex("swigluoai")},
        )
    )

    # real extracted records too
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(os.path.join(here, "..", "extract", "*.json"))):
        for rr in json.load(open(f))["records"]:
            if _short(rr.get("op", "")) in _KEYS:
                recs.append(rr)

    bad = 0
    keys = {}
    for r0 in recs:
        k0 = kernel_key(r0)
        s = shrink(r0)
        k1 = kernel_key(s)
        ok = k0 == k1 or s.get("key_changed_by_dtype")
        if not ok:
            bad += 1
            print("MISMATCH", r0["op"], k0, k1)
        for t in _all_tensors(s):
            assert t.get("dtype") not in _BFP, (r0["op"], t)
        assert s["mesh"]["shape"][0] <= 8 and s["mesh"]["shape"][1] <= 8
        keys.setdefault(_short(r0["op"]), set()).add(k0)
    # duplicates collapse
    pct = [kernel_key(r) for r in recs if r["op"] == "ttnn.experimental.deepseek_moe_post_combine_tilize"]
    assert len(set(pct)) == 1, set(pct)
    ext = [kernel_key(r) for r in recs if _short(r["op"]) == "extract"]
    assert len(set(ext)) == 1, set(ext)
    gate = {kernel_key(r) for r in recs if r["op"].endswith("deepseek_moe_gate")}
    assert len(gate) == 2, gate
    # quasar-sku topk_router -> FATAL key
    q = rec("ttnn.experimental.topk_router_gpt", [_T([32, 2880])], skus=("qsr_sim",))
    assert "FATAL" in kernel_key(q)[1]
    for op in sorted(keys):
        print("%-55s %2d key(s)" % (op, len(keys[op])))
        for k in sorted(keys[op], key=str):
            print("      ", k)
    print("records: %d, mismatches: %d" % (len(recs), bad))
    assert bad == 0
    print("OK")
