# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kernel keys + mesh/shape shrinking for multi-device (CCL) ops of the tier-1 inventory.

Plain python (no ttnn / torch import).  See ccl.md next to this file for the per-op selection
tables, minimum-mesh tables and file:line citations into ttnn/cpp/ttnn/operations/**.

    kernel_key(record) -> tuple   first element = predicted program factory (or composite path),
                                  then the path-deciding properties.
    shrink(record)     -> dict    NEW record: smallest mesh + per-device shapes with the same key.

Record format: ../SCHEMA.md ("ccl" sub-object, "mesh").  Optional extra ccl fields understood here:
    ccl["fabric"]  "1D" | "1D_RING" | "1D_NEIGHBOR_EXCHANGE" | "2D" | "2D_TORUS_X" | "2D_TORUS_Y" | "2D_TORUS_XY"
    ccl["wraps"]   bool, whether the op's axis is wrap-wired (Ring really closes).  shrink() always
                   writes it so the shrunk record keeps the effective topology explicit.
"""

from __future__ import annotations

import copy
import json
import math

UNRESOLVED = "UNRESOLVED"


class _Unresolved(Exception):
    pass


# --------------------------------------------------------------------------------------------
# value decoding
# --------------------------------------------------------------------------------------------
def _dec(v):
    """Decode a SCHEMA value encoding to a python value; tensors/cfg/mem stay dicts."""
    if isinstance(v, dict) and "k" in v:
        k = v["k"]
        if k == "expr":
            raise _Unresolved(str(v.get("v")))
        if k in ("lit", "dtype", "layout", "acts"):
            return v.get("v")
        return v
    return v


def _raw(r, name, pos=None):
    kw = r.get("kwargs") or {}
    if name in kw:
        return kw[name]
    args = r.get("args") or []
    if pos is not None and pos < len(args):
        return args[pos]
    return None


def _arg(r, name, pos=None, default=None):
    v = _raw(r, name, pos)
    if v is None:
        return default
    v = _dec(v)
    return default if v is None else v


def _present(r, name, pos=None):
    v = _raw(r, name, pos)
    if v is None:
        return False
    if isinstance(v, dict) and v.get("k") == "lit" and v.get("v") in (None, False):
        return False
    return True


def _is_t(v):
    return isinstance(v, dict) and v.get("k") == "t"


def _tensor(r, name=None, pos=0):
    v = _raw(r, name, pos) if name else ((r.get("args") or [None])[pos] if len(r.get("args") or []) > pos else None)
    if v is None and name is None and pos == 0:  # extract may pass the input by keyword
        kw = r.get("kwargs") or {}
        v = kw.get("input_tensor", kw.get("input_tensors"))
    if v is None:
        return None
    if isinstance(v, dict) and v.get("k") == "expr":
        raise _Unresolved(str(v.get("v")))
    if isinstance(v, dict) and v.get("k") == "tlist":
        v = (v.get("v") or [None])[0]
    if not _is_t(v):
        return None
    for d in v.get("shape") or []:
        if not isinstance(d, int):
            raise _Unresolved("tensor shape %r" % (v.get("shape"),))
    return v


def _topo_str(t):
    if t is None:
        return None
    t = str(t)
    for p in ("ttnn.ccl.Topology.", "ttnn.Topology.", "Topology."):
        if t.startswith(p):
            t = t[len(p) :]
    return t


# --------------------------------------------------------------------------------------------
# tensors
# --------------------------------------------------------------------------------------------
_ESIZE = {
    "BFLOAT16": 2.0,
    "FLOAT32": 4.0,
    "BFLOAT8_B": 1088 / 1024,
    "BFLOAT4_B": 576 / 1024,
    "UINT32": 4.0,
    "INT32": 4.0,
    "UINT16": 2.0,
    "UINT8": 1.0,
    "MXFP8_E4M3": 1056 / 1024,  # tile = 1024 B data + 32 B shared scales (data_format.hpp:133-135)
}
_BFP = ("BFLOAT8_B", "BFLOAT4_B")


def _padded(t):
    s = list(t["shape"])
    if t.get("layout", "TILE") == "TILE":
        for i in (-1, -2):
            if len(s) >= -i:
                s[i] = -(-s[i] // 32) * 32
    return s


def _nbytes(t):
    return math.prod(_padded(t)) * _ESIZE.get(t.get("dtype", "BFLOAT16"), 2.0)


def _mem(t_or_mem):
    if t_or_mem is None:
        return {}
    if t_or_mem.get("k") == "t":
        return t_or_mem.get("mem") or {}
    return t_or_mem


def _sharded(t_or_mem):
    m = _mem(t_or_mem)
    return m.get("layout", "INTERLEAVED") not in (None, "INTERLEAVED")


def _norm_dim(d, rank):
    return d + rank if d < 0 else d


def _dim_class(d, rank):
    d = _norm_dim(d, rank)
    if d == rank - 1:
        return "dim_last"
    if d == rank - 2:
        return "dim_second_last"
    return "dim0" if d == 0 else "dim_outer"


def _mem_cls(t_or_mem):
    m = _mem(t_or_mem)
    if not m:
        return "default"
    return "%s/%s" % (m.get("layout", "INTERLEAVED"), m.get("buffer", "DRAM"))


# --------------------------------------------------------------------------------------------
# mesh / topology
# --------------------------------------------------------------------------------------------
def _ccl(r):
    return r.get("ccl") or {}


def _mesh(r):
    s = (r.get("mesh") or {}).get("shape") or [1, 1]
    if len(s) == 1:
        s = [1, s[0]]
    return [int(x) for x in s]


def _skus(r):
    return [str(s) for s in (r.get("mesh") or {}).get("skus") or []]


def _arch(r):
    sk = _skus(r)
    if any(s.startswith("bh") for s in sk):
        return "BLACKHOLE"
    if any(s.startswith("wh") for s in sk):
        return "WORMHOLE_B0"
    if any("qsr" in s or "quasar" in s for s in sk):
        return "QUASAR"
    return "WORMHOLE_B0"


def _axis(r):
    a = _ccl(r).get("cluster_axis", None)
    if a is None:
        a = _arg(r, "cluster_axis")
    if isinstance(a, list):  # neighbor_pad_async list form
        a = a[0] if a else None
    return a


def _ring_size(r, axis="__auto__"):
    c = _ccl(r)
    if c.get("ring_size") is not None:
        return int(c["ring_size"])
    m = _mesh(r)
    a = _axis(r) if axis == "__auto__" else axis
    return m[a] if a in (0, 1) else m[0] * m[1]


def _wires(r, axis, n):
    """Is the op's axis wrap-wired?  ccl_common.cpp:175 (needs n>2) + per-SKU guess (see ccl.md)."""
    if n <= 2:
        return False
    c = _ccl(r)
    if c.get("wraps") is not None:
        return bool(c["wraps"])
    m = _mesh(r)
    for s in _skus(r):
        if "galaxy" in s or s.startswith("bh_sc"):
            return True  # 6U galaxies: torus on both axes
        if "llmbox" in s or "t3k" in s:  # T3K: only the 1x8 (or 8x1) view closes the ring
            return m in ([1, 8], [8, 1])
        if "qb2" in s or "quietbox" in s:  # 4 BH chips in a ring, only as 1x4 / 4x1
            return m in ([1, 4], [4, 1])
    return False


def _fabric(r, topo_req=None):
    c = _ccl(r)
    f = c.get("fabric")
    if f:
        return str(f).upper().replace("FABRIC_", "")
    if topo_req in ("Mesh", "Torus"):
        return "2D_TORUS_XY" if topo_req == "Torus" else "2D"
    if topo_req == "Ring":
        return "1D_RING"
    return "1D"


def _fdim(fab):
    return "2D" if fab.startswith("2D") else "1D"


def _topo(r, default="Linear", downgrade=True):
    """Effective topology (get_usable_topology, ccl_common.cpp:227-250)."""
    t = _topo_str(_ccl(r).get("topology")) or _topo_str(_arg(r, "topology")) or default
    if not downgrade:
        return t
    a = _axis(r)
    n = _ring_size(r)
    if t in ("Ring", "Torus") and not _wires(r, a, n):
        return "Mesh" if t == "Torus" else "Linear"
    return t


def _rclass(topo, n, even_req=False):
    if n <= 1:
        return "n1"
    if topo in ("Ring", "Torus"):
        if n == 2:
            return "ring2"
        return "ring_even" if n % 2 == 0 else "ring_odd"
    if n == 2:
        return "line2"
    if even_req:
        return "line_even" if n % 2 == 0 else "line_odd"
    return "line3+"


def _n_series(cls, n_orig):
    """Ring sizes of the same class, smallest first, up to the original."""
    t = _TARGET_N[cls]
    step = 2 if cls in ("line_even", "line_odd", "ring_even", "ring_odd") else 1
    if cls in ("n1", "line2", "ring2"):
        return [t]
    return list(range(t, max(t, n_orig) + 1, step))


_TARGET_N = {"n1": 1, "line2": 2, "ring2": 2, "line3+": 3, "line_odd": 3, "line_even": 4, "ring_odd": 3, "ring_even": 4}


def _links(r, default=1):
    nl = _ccl(r).get("num_links")
    if nl is None:
        nl = _arg(r, "num_links", default=default)
    if isinstance(nl, list):
        nl = nl[0]
    return int(nl) if nl is not None else default


def _lcls(nl):
    return "links1" if nl <= 1 else "links2+"


def _axis_cls(r):
    a = _axis(r)
    m = _mesh(r)
    if a is None:
        return "axis_none_2d" if (m[0] > 1 and m[1] > 1) else "axis_none_1d"
    return "axis%d" % a


# --------------------------------------------------------------------------------------------
# per-op keys
# --------------------------------------------------------------------------------------------
_ALIGN = {"WORMHOLE_B0": {"L1": 16, "DRAM": 32}, "BLACKHOLE": {"L1": 16, "DRAM": 64}, "QUASAR": {"L1": 16, "DRAM": 64}}


def _rm_page_aligned(t, arch):
    if t.get("layout") == "TILE":
        return True
    buf = _mem(t).get("buffer", "DRAM")
    return (t["shape"][-1] * _ESIZE.get(t.get("dtype"), 2.0)) % _ALIGN[arch][buf] == 0


def _gather_dim_tile_padded(t, d):
    if t.get("layout", "TILE") != "TILE":
        return False
    rank = len(t["shape"])
    d = _norm_dim(d, rank)
    return (d == rank - 1 or d == rank - 2) and t["shape"][d] % 32 != 0


def _key_all_gather(r):
    """ttnn.all_gather: all_gather.cpp:20-150, all_gather_device_operation.cpp:253-361."""
    t = _tensor(r)
    d = int(_ccl(r).get("dim", _arg(r, "dim", 1, -1)))
    arch = _arch(r)
    rank = len(t["shape"])
    out_mem = _arg(r, "memory_config")
    a = _axis(r)
    m = _mesh(r)
    n = _ring_size(r)
    topo = _topo(r, default="Ring" if _wires(r, a, n) else "Linear")
    fab = _fabric(r, topo)
    nl = _links(r)
    # kernel sources: {unicast,multicast}_{reader,writer}.cpp; only FABRIC_2D gates code (multicast_writer.cpp:14,131);
    # sharding / gather dim / persistent output only change walk geometry (runtime + numeric CT args) -> collapsed.
    common = (
        _rclass(topo, n),  # min mesh / topology
        topo,
        "FABRIC_2D" if _fdim(fab) == "2D" else "fabric1d",
        _axis_cls(r),
    )
    if _gather_dim_tile_padded(t, d) or not _rm_page_aligned(t, arch):
        return ("composite_all_gather",) + common
    true_2d = _fdim(fab) == "2D" and a is None and m[0] > 1 and m[1] > 1
    if true_2d:
        f = "AllGatherMulticastFactory"
    elif fab == "1D_NEIGHBOR_EXCHANGE":
        f = "AllGatherUnicastFactory"
    else:
        b = _nbytes(t)
        unicast = False
        if arch == "WORMHOLE_B0":
            if topo in ("Ring", "Torus"):
                thr = 32 * 1024 if (_fdim(fab) == "2D" and n >= 8) else 48 * 1024
                unicast = b >= max(1, nl) * thr
            elif _fdim(fab) == "2D":
                unicast = n >= 8 and b >= 2 * 1024 * 1024
        elif arch == "BLACKHOLE":
            ring = topo in ("Ring", "Torus")
            busiest = b * (n - 1) / ((2 if ring else 1) * max(1, nl))
            unicast = busiest >= (233000 if ring else 1050000)
        f = "AllGatherUnicastFactory" if unicast else "AllGatherMulticastFactory"
    # unicast: use_mux (unicast_writer.cpp:70 `if constexpr (use_mux)`) = workers_per_dir > 1, which holds whenever
    # >= 2 workers/dir fit (all_gather_unicast_factory.cpp:243-278) -> constant; relay/multi-link are numeric.
    return (f,) + common


def _llama_sharded_ag(t, out_mem):
    """composite_common.cpp:206-284 (exact llama shapes)."""
    if t is None or not _sharded(t) or not _sharded(out_mem or t) or t.get("layout") != "TILE":
        return False
    om = _mem(out_mem or t)
    im = _mem(t)
    p = _padded(t)
    if len(p) != 4 or im.get("buffer") != "L1" or om.get("buffer") != "L1":
        return False
    ish = (im.get("shard") or {}).get("shape")
    osh = (om.get("shard") or {}).get("shape")

    def ncores(mm):
        g = (mm.get("shard") or {}).get("grid") or []
        return sum((x1 - x0 + 1) * (y1 - y0 + 1) for x0, y0, x1, y1 in g)

    pat = (p, im.get("layout"), om.get("layout"), ish, osh, ncores(im), ncores(om))
    return pat in (
        ([1, 1, 32, 960], "WIDTH_SHARDED", "WIDTH_SHARDED", [32, 32], [32, 160], 30, 24),
        ([1, 8, 32, 128], "HEIGHT_SHARDED", "HEIGHT_SHARDED", [32, 128], [32, 128], 8, 32),
        ([1, 1, 32, 32], "WIDTH_SHARDED", "WIDTH_SHARDED", [32, 32], [32, 128], 1, 1),
    )


def _mux(data_per_link, nwpl):
    if nwpl is not None:
        return "mux" if int(nwpl) != 1 else "no_mux"
    return "mux" if data_per_link > 4 * 1024 else "no_mux"


def _key_all_gather_async(r):
    """all_gather_async.cpp:20-140, all_gather_async_device_operation.cpp:94-125, default_pf.cpp:42-90,319-334."""
    t = _tensor(r)
    d = int(_ccl(r).get("dim", _arg(r, "dim", 2 if _is_t(_raw(r, "persistent_output_buffer", 1)) else 1, -1)))
    rank = len(t["shape"])
    out_mem = _arg(r, "memory_config")
    n = _ring_size(r)
    topo = _topo(r, default="Ring")
    nl = _links(r)
    via_bcast = bool(_arg(r, "use_broadcast", default=False))
    common = (_rclass(topo, n), topo, _axis_cls(r))
    if _llama_sharded_ag(t, out_mem):
        return ("LlamaShardedMeshWorkloadFactory",) + common + (tuple(_padded(t)), _mem_cls(t), _mem_cls(out_mem))
    if via_bcast:
        return ("AllGatherViaBroadcastFactory",) + common
    if t.get("layout") == "ROW_MAJOR" or _gather_dim_tile_padded(t, d):
        return ("composite_all_gather(Linear)",) + common + (_dim_class(d, rank),)
    reverse = bool(_arg(r, "reverse_order", default=False) or r.get("op", "").endswith("_reversed"))
    if reverse and _padded(t)[-1] % (32 * n):
        # validate: reverse_order needs width % (32 * num_devices) == 0 (all_gather_async_default_program_factory.cpp:129)
        return ("INVALID:reverse_order width", n)
    out_bytes = _nbytes(t) * n
    dpl = out_bytes * (n - 1) / n / max(1, nl) / (2 if topo == "Ring" else 1)
    return (
        "DefaultMeshWorkloadFactory",
        *common,
        "INPUT_IS_SHARDED" if _sharded(t) else "-",
        "OUTPUT_IS_SHARDED" if _sharded(out_mem or t) else "-",
        _mux(dpl, _arg(r, "num_workers_per_link")),  # #ifdef USE_WORKER_MUX (minimal_default_writer.cpp:51)
        "reverse"
        if (_arg(r, "reverse_order", default=False) or r.get("op", "").endswith("_reversed"))
        else "fwd",  # if constexpr (reverse) (reader.cpp:231)
        "gather_dim%d" % (_norm_dim(d, rank) + max(0, 4 - rank)),  # if constexpr (gather_dim == ..) (reader.cpp:265)
    )


def _rs_composite(t, d, n):
    """composite_common.cpp:33-62."""
    rank = len(t["shape"])
    d = _norm_dim(d, rank)
    if t["shape"][d] % n != 0:
        return False
    if t.get("layout") == "ROW_MAJOR":
        return True
    out = t["shape"][d] // n
    return (d == rank - 1 and out % 32) or (d == rank - 2 and out % 32)


def _rs_ring_line_key(r, t, d, n, topo, nl, inter_mem, out_mem, knobs_nwpl):
    rank = len(t["shape"])
    nd = _norm_dim(d, rank) + (4 - rank if rank < 4 else 0)
    dpl = _nbytes(t) * (n - 1) / n / max(1, nl) / (2 if topo == "Ring" else 1)
    runtime_rows = (
        topo == "Linear"
        and nd == 3
        and t.get("layout") == "TILE"
        and not _sharded(t)
        and not (inter_mem is not None and _sharded(inter_mem))
        and not _sharded(out_mem or t)
        and (len(t["shape"]) < 4 or (t["shape"][0] == 1 and t["shape"][1] == 1))
        and knobs_nwpl is not None
        and _arg(r, "chunks_per_sync") is not None
    )
    return (
        _rclass(topo, n),  # line2 vs line3+: if constexpr (!sync_with_other_direction) (line writer :81)
        "dim0_kernels" if nd == 0 else "dimN_kernels",  # separate sources (program.cpp:887-993)
        "dim%d" % nd,  # if constexpr (dim == 3/2/1) (ring reader :54, line writer :324)
        "runtime_rows" if runtime_rows else "-",  # if constexpr (runtime_rows) (line writer :298)
        "INPUT_IS_SHARDED" if _sharded(t) else "-",
        "INTERMEDIATE_IS_SHARDED" if (inter_mem is not None and _sharded(inter_mem)) else "-",
        "OUTPUT_IS_SHARDED" if _sharded(out_mem or t) else "-",
        _mux(dpl, knobs_nwpl),
        _axis_cls(r),
    )


def _key_reduce_scatter(r, _axis_override="__none__"):
    """ttnn.reduce_scatter: reduce_scatter.cpp:56-239."""
    t = _tensor(r)
    d = int(_ccl(r).get("dim", _arg(r, "dim", 1, -1)))
    m = _mesh(r)
    a = _axis(r) if _axis_override == "__none__" else _axis_override
    if a is None and m[0] > 1 and m[1] > 1:
        subs = []
        for ax in (0, 1):
            rr = copy.deepcopy(r)
            rr.setdefault("ccl", {})["cluster_axis"] = ax
            rr["ccl"]["ring_size"] = m[ax]
            subs.append(_key_reduce_scatter(rr))
        return ("reduce_scatter_per_axis_loop", tuple(subs))
    n = _ring_size(r)
    topo = _topo(r, default="Ring" if _wires(r, a, n) else "Linear")
    fab = _fabric(r, topo)
    nl = _links(r)
    if _rs_composite(t, d, n):
        return ("composite_reduce_scatter", _rclass(topo, n), _axis_cls(r))
    knobs = any(
        _present(r, k)
        for k in (
            "chunks_per_sync",
            "num_workers_per_link",
            "num_buffers_per_channel",
            "compute_kernel_config",
            "intermediate_memory_config",
        )
    ) or bool(_arg(r, "use_l1_small_for_semaphores", default=False))
    rank = len(t["shape"])
    dn = _norm_dim(d, rank)
    pages = _padded(t)[dn] // (32 if dn >= rank - 2 and t.get("layout") == "TILE" else 1)
    direct = (
        topo in ("Ring", "Torus")
        and not knobs
        and t.get("layout") == "TILE"
        and rank >= 2
        and (_fdim(fab) == "1D" or topo in ("Ring", "Torus"))
        and pages % n == 0
        and t["shape"][dn] == _padded(t)[dn]
        and _nbytes(t) <= 512 * 1024
    )
    if direct:
        return _direct_key(r, t, n, topo, persistent=False)
    f = "ReduceScatterProgram/Ring" if topo == "Ring" else "ReduceScatterProgram/Line"
    return (f,) + _rs_ring_line_key(
        r,
        t,
        d,
        n,
        topo,
        nl,
        _arg(r, "intermediate_memory_config"),
        _arg(r, "memory_config"),
        _arg(r, "num_workers_per_link"),
    )


def _direct_key(r, t, n, topo, persistent):
    """reduce_scatter_minimal_direct factory (reduce_scatter_minimal_direct_factory.cpp:217-400).
    compute: if constexpr (num_devices % 2 == 0) (..._compute.cpp:63)            -> ring parity class
    reader/writer: if constexpr (arrivals_in_cb) (..._reader.cpp:154, _writer.cpp:199): staging is L1
        HEIGHT_SHARDED when the per-core shard (2 x chunks x n pages ~ 2 x input bytes) <= 640 KB
        (op_device_operation.cpp:36-86) -- approximated with the input byte size.
    writer: if constexpr (needs_init_sync) (_writer.cpp:121): false only when BOTH persistent output and staging are
        given (factory.cpp:217)."""
    acc = 2.0 if t.get("dtype") in ("FLOAT32",) else 1.0
    arrivals_in_cb = 2 * _nbytes(t) * acc <= 640 * 1024
    return (
        "ReduceScatterMinimalDirect",
        _rclass(topo, n),
        _axis_cls(r),
        "ARRIVALS_IN_CB" if arrivals_in_cb else "staging_readback",
        "no_init_sync" if persistent else "init_sync",
    )


def _key_rs_direct_op(r):
    """ttnn.experimental.reduce_scatter_minimal_direct: ring/torus axis required (factory.cpp:249-256)."""
    t = _tensor(r)
    n = _ring_size(r)
    topo = _topo(r, default="Ring" if _wires(r, _axis(r), n) else "Linear")
    pb = _raw(r, "persistent_buffers")
    persistent = isinstance(pb, dict) and pb.get("k") == "tlist" and len(pb.get("v") or []) >= 2
    if topo not in ("Ring", "Torus"):
        return ("ReduceScatterMinimalDirect:INVALID(needs wrapped axis)", _rclass(topo, n), _axis_cls(r))
    return _direct_key(r, t, n, topo, persistent)


def _key_ag_concat(r):
    """all_gather_concat (llama concat-heads fused): one factory; Linear/Ring neighbours
    (all_gather_concat_program_factory.cpp:185-190); output cores % ring_size == 0 (:511) -> n kept exactly."""
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    return ("AllGatherConcatProgramFactory", topo, "n%d" % n, _axis_cls(r))


def _key_agmm_async(r):
    """all_gather_matmul_async: all_gather_async default builder + fused matmul; 2D-mcast vs 1D-mcast matmul helper
    chosen by program_config kind (all_gather_matmul_async_program_factory.cpp:78-106); Linear+fused rejected
    (all_gather_async_default_program_factory.cpp:221)."""
    t = _tensor(r)
    n = _ring_size(r)
    topo = _topo(r, default="Ring")
    pc = _raw(r, "program_config")
    kind = pc.get("kind") if isinstance(pc, dict) else None
    mm = "mm2d" if kind == "MatmulMultiCoreReuseMultiCastProgramConfig" else ("mm1d" if kind else "mm_auto")
    nwpl = _arg(r, "num_workers_per_link")
    dpl = _nbytes(t) * n * (n - 1) / n / max(1, _links(r)) / (2 if topo == "Ring" else 1)
    return (
        "AllGatherMatmulAsyncProgramFactory",
        mm,
        topo,
        _rclass(topo, n),
        _axis_cls(r),
        "bias" if _present(r, "bias") else "-",
        "act" if _present(r, "activation") else "-",
        "INPUT_IS_SHARDED" if _sharded(t) else "-",
        "OUTPUT_IS_SHARDED" if _sharded(_arg(r, "memory_config_ag") or t) else "-",
        _mux(dpl, nwpl),
    )


def _key_rs_minimal_async(r):
    """reduce_scatter_minimal_async.cpp:47-99; device op :50-58; program.cpp:592 (even ring)."""
    t = _tensor(r)
    d = int(_ccl(r).get("dim", _arg(r, "dim", 2, -1)))
    n = _ring_size(r)
    topo = _topo(r, default="Ring")
    nl = _links(r)
    if _rs_composite(t, d, n):
        return ("composite_reduce_scatter", _rclass(topo, n), _axis_cls(r))
    f = "RingReduceScatterProgramFactory" if topo == "Ring" else "LineReduceScatterProgramFactory"
    inter = _arg(r, "intermediate_memory_config")
    return (f,) + _rs_ring_line_key(
        r, t, d, n, topo, nl, inter, _arg(r, "memory_config"), _arg(r, "num_workers_per_link")
    )


def _finding_scatter_dim(t, n):
    """all_reduce_async.cpp:30-62."""
    s = list(_padded(t))
    if t.get("layout") == "TILE":
        s[-1] //= 32
        if len(s) >= 2:
            s[-2] //= 32
    for i in range(len(s) - 1, -1, -1):
        if s[i] % n == 0:
            return i
    return len(s)


def _sub_record(r, op, t, dim, mem=None, extra_kw=None):
    rr = copy.deepcopy(r)
    rr["op"] = op
    rr["args"] = [t]
    kw = {"dim": {"k": "lit", "v": dim}}
    if mem is not None:
        kw["memory_config"] = mem
    kw.update(extra_kw or {})
    rr["kwargs"] = kw
    rr.setdefault("ccl", {})["dim"] = dim
    return rr


def _key_all_reduce(r, experimental=False):
    """ttnn.all_reduce -> all_reduce_async composite (all_reduce.cpp:20-57; all_reduce_async.cpp:317-508)."""
    if experimental and (_is_t(_raw(r, "buffer_tensor", 1))):
        return _key_all_reduce_async_dev(r)
    t = _tensor(r)
    m = _mesh(r)
    a = _axis(r)
    if a is None and m[0] > 1 and m[1] > 1 and not experimental:
        subs = []
        for ax in (0, 1):
            rr = copy.deepcopy(r)
            rr.setdefault("ccl", {})["cluster_axis"] = ax
            rr["ccl"]["ring_size"] = m[ax]
            subs.append(_key_all_reduce(rr))
        return ("all_reduce_per_axis_loop", tuple(subs))
    n = _ring_size(r)
    rank = len(t["shape"])
    sd = _finding_scatter_dim(t, n)
    cd = 0 if sd == rank else sd
    ag_comp = t.get("layout") == "ROW_MAJOR" or _gather_dim_tile_padded(t, cd)
    rs_comp = bool(_rs_composite(t, cd, n))
    topo = _topo(r, default="Ring" if _wires(r, a, n) else "Linear")
    if ag_comp or rs_comp or sd != cd:
        return (
            "all_reduce:all_gather+local_sum",
            _rclass(topo, n),
            _axis_cls(r),
            "in_sharded" if _sharded(t) else "in_il",
        )
    tin = copy.deepcopy(t)
    if _sharded(t):
        tin["mem"] = {"layout": "INTERLEAVED", "buffer": _mem(t).get("buffer", "DRAM"), "shard": None}
    out_mem = _arg(r, "memory_config") or tin.get("mem")
    tsc = copy.deepcopy(tin)
    tsc["shape"][sd] = tsc["shape"][sd] // n
    use_rs_async = experimental and _present(r, "rs_global_semaphores") and _present(r, "barrier_semaphores")
    use_ag_async = experimental and _present(r, "ag_global_semaphores") and _present(r, "barrier_semaphores")
    if use_rs_async:
        rs = _key_rs_minimal_async(
            _sub_record(r, "ttnn.experimental.reduce_scatter_minimal_async", tin, sd - rank, out_mem)
        )
    else:
        rs = _key_reduce_scatter(
            _sub_record(r, "ttnn.reduce_scatter", tin, sd - rank, {"k": "mem", **out_mem} if out_mem else None)
        )
    if use_ag_async:
        ag = _key_all_gather_async(_sub_record(r, "ttnn.experimental.all_gather_async", tsc, sd - rank))
    else:
        ag = _key_all_gather(_sub_record(r, "ttnn.all_gather", tsc, sd - rank))
    return ("all_reduce:reduce_scatter+all_gather", "s2i_first" if _sharded(t) else "-", rs, ag)


def _key_all_reduce_async_dev(r):
    """all_reduce_async device op (llama TG): device_operation.cpp:21-175, program_factory.cpp:180-1125."""
    t = _tensor(r)
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    return (
        "AllReduceAsyncMeshWorkloadFactory",
        "one_shot" if _arg(r, "one_shot", default=False) else "two_phase",
        _rclass(topo, n, even_req=True),
        topo,
        _axis_cls(r),
        "residual"
        if _present(r, "residual_tensor")
        else "-",  # if constexpr (fuse_residual) (compute/reduction.cpp:36)
        "fp32_acc" if _arg(r, "fp32_dest_acc", default=True) else "-",  # compute-kernel fp32_dest_acc_en
    )


def _key_high_bw_all_gather(r):
    """experimental/high_bw_all_gather fabric_factory.cpp:356-571; device_operation.cpp:288-553."""
    t = _tensor(r)
    m = _mesh(r)
    a = _axis(r)
    nl = _links(r)
    if a is None:
        fab = _fabric(r, "Torus" if _ccl(r).get("wraps") else "Mesh")
        torus = fab in ("2D_TORUS_XY",) and m[0] >= 3 and m[1] >= 3
        cyl = m == [4, 4] and fab in ("2D_TORUS_X", "2D_TORUS_Y") and nl >= 2
        plan = "dual_hamiltonian" if torus else ("cylinder_3cycle" if cyl else "snake")
    else:
        n = _ring_size(r)
        topo = _topo(r, default="Ring" if _wires(r, a, n) else "Linear")
        plan = "axis_ring" if topo == "Ring" and n > 2 else "axis_line"
    extra = tuple(
        k
        for k in (
            "input_batch_index",
            "input_batch_index_tensor",
            "gathered_prefix_tensor",
            "gathered_slab_global",
            "ready_semaphore",
            "full_mesh_outer_axis",
        )
        if _present(r, k)
    )
    return (
        "HighBwAllGatherFabricFactory",
        plan,
        _axis_cls(r),
        "nd_sharded_in" if _sharded(t) else "interleaved_in",
        t.get("layout"),
        extra,
    )


def _key_deepseek_rs(r):
    """deepseek_moe_reduce_scatter.cpp:31-38; device_operation.cpp:30-141 (8 devices, Ring)."""
    t = _tensor(r, "input_tensors", 0)
    n = _ring_size(r)
    topo = _topo(r, default="Ring")
    return ("DeepseekMoeReduceScatterProgramFactory", topo, "n%d" % n, _axis_cls(r))


def _key_agmm(r):
    """all_gather_minimal_matmul_async: device_operation.cpp:168-813, program_factory.cpp:476-1358."""
    n = _ring_size(r)
    topo = _topo(r, default="Ring")
    fab = _fabric(r, topo)
    fsdp = _present(r, "persistent_weight_buffer")
    flags = tuple(
        name
        for name, on in (
            ("FUSE_BIAS", _present(r, "bias_tensor")),
            ("FUSE_SWIGLU", bool(_arg(r, "fuse_swiglu", default=False))),
            ("GATHER_IN1/TRANSPOSE_B", bool(_arg(r, "gather_in1", default=False))),
            ("FUSE_TERNARY", _present(r, "addcmul_input_tensor1")),
            ("ACT", _present(r, "fused_activation")),
            ("FSDP_FUSED", fsdp),
            ("mcast", bool(_arg(r, "use_mcast", default=False))),
            ("swiglu_last_chunk", bool(_arg(r, "swiglu_last_chunk", default=False))),
        )
        if on
    )
    return (
        "AllGatherMinimalMatmulAsyncProgramFactory",
        topo,
        "IS_LINEAR" if topo == "Linear" else "-",
        _fdim(fab),
        _rclass(topo, n),
        _axis_cls(r),
        flags,
    )


def _key_sagmm(r):
    """strided_all_gather_minimal_matmul_async: op.cpp:18-248 (no topology downgrade)."""
    n = _ring_size(r)
    topo = _topo(r, default="Ring", downgrade=False)
    flags = tuple(
        name
        for name, on in (
            ("bias", _present(r, "bias")),
            ("act", _present(r, "fused_activation")),
            ("ternary", _present(r, "fused_ternary_input_a")),
            ("swiglu", bool(_arg(r, "fuse_swiglu", default=False))),
            ("read_local_slice", bool(_arg(r, "read_local_slice_from_input", default=False))),
        )
        if on
    )
    return (
        "StridedAllGatherMinimalMatmulAsyncProgramFactory",
        topo,
        _rclass(topo, n),
        _axis_cls(r),
        flags,
        "agg:%s" % _arg(r, "mm_signal_aggregator_mode", default="Auto"),  # aggregator cores vs reader signalling
    )


def _key_mmrs(r):
    """matmul_reduce_scatter_async: always ring RS builder; ring_size = all devices (device_operation.cpp:216)."""
    m = _mesh(r)
    n = m[0] * m[1]
    topo = _topo(r, default="Ring")
    pc = _raw(r, "program_config")
    return (
        "MatmulReduceScatterAsyncProgramFactory",
        topo,
        _rclass(topo, n, even_req=True),
        "bias" if _present(r, "bias") else "-",
        "act" if _present(r, "activation") else "-",
        "OUTPUT_IS_SHARDED" if _sharded(_arg(r, "memory_config_rs") or {}) else "-",
    )


def _key_mmrs_prefill(r):
    """matmul_reduce_scatter_prefill.cpp:30-174; program_factory.cpp:465-860."""
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    ring = topo == "Ring" and n >= 3
    sched = "Line" if not ring else ("RingBalanced" if n % 2 == 0 else "RingUnbalanced")
    return (
        "MatmulReduceScatterPrefillProgramFactory",
        sched,
        "line2" if (not ring and n == 2) else ("line3+" if not ring else _rclass(topo, n)),
        _axis_cls(r),
        "scatter%d"
        % int(_arg(r, "scatter_dim", default=-2)),  # block shape / resident operand (program_factory.cpp:465-608)
    )


def _key_mmsrs(r):
    """minimal_matmul_strided_reduce_scatter_async: op.cpp:170-405 (Ring mandatory, no downgrade)."""
    n = _ring_size(r)
    topo = _topo(r, default="Ring", downgrade=False)
    flags = tuple(
        name
        for name, on in (
            ("bias", _present(r, "bias")),
            ("act", _present(r, "fused_activation")),
            ("FUSE_RS_ADDCMUL", _present(r, "addcmul_input_tensor1")),
            ("mm_window(L1 mm out)", _present(r, "mm_window_blocks")),
        )
        if on
    )
    return (
        "MinimalMatmulStridedReduceScatterAsyncProgramFactory",
        topo,
        _rclass(topo, n),
        _axis_cls(r),
        flags,
        "OUTPUT_IS_SHARDED" if _sharded(_arg(r, "rs_output_mem_config") or {}) else "-",
        "INTERMEDIATE_IS_SHARDED" if _sharded(_arg(r, "rs_intermediate_mem_config") or {}) else "-",
    )


def _key_llama_rs(r):
    """llama_reduce_scatter: device_operation.cpp:22-83 (axis 1, ring 2|4); program_factory.cpp:23-491."""
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    op = r.get("op", "")
    if op.endswith("llama_rs_matmul"):
        f = "RSMatmulProgramFactory"
        mode = "fused_second_weight" if _present(r, "second_weight_tensor") else "rs_tensor"
    elif op.endswith("create_heads"):
        f = "LlamaReduceScatterCreateHeadsProgramFactory"
        mode = "llama_cores" if _arg(r, "use_optimal_ccl_for_llama", default=False) else "-"
    else:
        f = "LlamaReduceScatterDeviceOperation::LlamaReduceScatterAdd"
        mode = "-"
    return (f, mode, "DEVICE_ORDER:%s" % topo, "n%d" % n, _axis_cls(r))


def _key_llama_agmm(r):
    """llama_all_gather_matmul_async: device_operation.cpp:18-234; program_factory.cpp:149-334."""
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    return ("LlamaAllGatherMatmulAsyncProgramFactory", topo, "n%d" % n, _axis_cls(r))


def _key_a2a_generic(r):
    """all_to_all_async_generic program_factory.cpp:61-553; device_operation.cpp:150-357."""
    t = _tensor(r)
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    fab = _fabric(r, topo)
    out_mem = _arg(r, "memory_config") or _mem(t)
    pages = math.prod(_padded(t)) // (1024 if t.get("layout") == "TILE" else t["shape"][-1])
    if t.get("layout") == "ROW_MAJOR":
        sched = "tilize_input"
    elif (
        pages > 4
        and _mem(out_mem).get("layout", "INTERLEAVED") == "INTERLEAVED"
        and _mem(out_mem).get("buffer", "DRAM") == "DRAM"
    ):
        sched = "bank_owned"
    else:
        sched = "direction_owned"
    return ("AllToAllAsyncGenericProgram", sched, _fdim(fab), topo, _rclass(topo, n), _axis_cls(r))


def _key_a2a_dispatch(r):
    """all_to_all_dispatch: all_to_all_dispatch.cpp:56-90; program_factory.cpp:243-393."""
    a = _axis(r)
    m = _mesh(r)
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    if a is None and m[0] > 1 and m[1] > 1:
        topo_dim = "2d_topology"
    else:
        topo_dim = "1d_topology"
    return (
        "AllToAllDispatchSparse",
        _ccl(r).get("transfer_mode", "FullPacket(assumed)"),
        topo_dim,
        topo,
        _rclass(topo, n) if a is not None else "mesh%dx%d_cls%s" % (min(m[0], 4), min(m[1], 4), topo),
        _axis_cls(r),
        "ring_completion" if (topo == "Ring" and a is not None and n > 2) else "-",
    )


def _key_a2a_combine(r):
    """all_to_all_combine: device_operation.cpp:17-105 (axis required); program_factory.cpp:192-244."""
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    return (
        "AllToAllCombineFromSparse",
        topo,
        _rclass(topo, n),
        _axis_cls(r),
        "REPLICATE_GROUP_AXIS" if _axis(r) is not None else "-",
        "locally_reduced" if _arg(r, "local_reduce", default=False) else "-",
        "out_given"
        if _present(r, "output_tensor")
        else "host_moreh_full_prefill",  # extra program (all_to_all_combine.cpp:63)
    )


def _key_a2a_dispatch_meta(r):
    """all_to_all_dispatch_metadata: program_factory.cpp:384-928; device_operation.cpp:17-128."""
    n = _ring_size(r)
    topo = _topo(r, default="Ring" if _wires(r, _axis(r), n) else "Linear")
    sem_all = _present(r, "cross_device_semaphore") and _present(r, "output_tensors")
    return (
        "AllToAllDispatchMetadataSparse",
        "DISPATCH_ALGORITHM:%s" % _arg(r, "dispatch_algorithm", default="SPARSE_MCAST_SHORTEST_PATH"),
        "USE_MUX" if str(_arg(r, "worker_mode", default="DIRECT")).split(".")[-1] != "DIRECT" else "-",
        "SKIP_INIT_SEMAPHORE" if sem_all else "-",
        topo,
        _rclass(topo, n),
        _axis_cls(r),
    )


def _key_selective_combine(r):
    """selective_reduce_combine: program_factory.cpp:194-399 (CCL path; LOCAL_COMBINE unreachable from python)."""
    n = _ring_size(r)
    topo = _topo(r, default="Linear")
    return ("UnifiedSelectReduce", "ccl_mux_path", topo, _rclass(topo, n), _axis_cls(r))


def _key_p2p(r):
    """point_to_point_device_op.cpp:48-305."""
    s = _arg(r, "sender_coord", 1)
    d = _arg(r, "receiver_coord", 2)
    t = _tensor(r)
    if isinstance(s, dict) or isinstance(d, dict):
        raise _Unresolved("coords")
    s, d = list(s), list(d)
    fab = _fabric(r, _topo_str(_arg(r, "topology")) or "Linear")
    if s == d:
        return ("SendReceive:local_copy",)
    same_line = s[0] == d[0] or s[1] == d[1]
    m = _mesh(r)
    route = "direct"
    topo = _topo_str(_ccl(r).get("topology")) or _topo_str(_arg(r, "topology")) or "Linear"
    if same_line and topo == "Ring":
        ax = 1 if s[0] == d[0] else 0
        size = m[ax]
        dist = abs(s[ax] - d[ax])
        if _wires(r, ax, size) and size - dist < dist:
            route = "wrap"
    return ("SendReceive:send+receive", _fdim(fab), "same_line" if same_line else "not_aligned(1D throws)", route)


def _key_send_recv(r):
    """send_recv_async program factories (send :113-275, recv :105-207)."""
    t = _tensor(r) or _tensor(r, "output_tensor")
    sock_buf = _ccl(r).get("socket_buffer", "L1(assumed)")
    page = (
        _nbytes(t) / max(1, math.prod(_padded(t)) // 1024)
        if t.get("layout") == "TILE"
        else t["shape"][-1] * _ESIZE.get(t["dtype"], 2)
    )
    split = page > _ccl(r).get("max_packet_bytes", 4352)
    f = "SendAsyncProgramFactory" if r.get("op", "").endswith("send_async") else "RecvAsyncProgramFactory"
    return (f, "socket:%s" % sock_buf, "page_split" if split else "pages_per_packet>0")


def _key_neighbor_pad(r):
    """neighbor_pad_async program_factory.cpp:67-523 (neighbours always Linear). First/last device are runtime
    args (program_factory.cpp:486-488, 574-575) and ring_size is a numeric arg, so a line of 2 runs the same
    kernels as a longer line: the class is only n1 vs line2+."""
    dims = _arg(r, "dim", 1)
    two = isinstance(dims, list) and len(dims) == 2
    n = _ring_size(r)
    return (
        "NeighborPadAsyncMeshWorkloadFactory",
        "two_pad_dims" if two else "one_pad_dim",
        "n1" if n <= 1 else "line2+",
        _axis_cls(r),
        "mode:%s" % _arg(r, "padding_mode", default="zeros"),
        "t_front_pad" if int(_arg(r, "t_front_pad", default=0) or 0) > 0 else "-",
    )


def _key_mesh_partition(r):
    """mesh_partition: NO inter-device traffic; MeshPartition -> SliceOp factory (program_factory.cpp:119-142)."""
    t = _tensor(r)
    d = int(_arg(r, "dim", 1, -1))
    rank = len(t["shape"])
    # SliceOp factory choice depends on layout / sharding (mesh_partition_program_factory.cpp:129)
    return ("MeshPartition(SliceOp factory)", _axis_cls(r), t.get("layout"), "sharded" if _sharded(t) else "il")


def _key_ring_joint(r):
    """ring_joint_sdpa: device_operation.cpp:412-1713; program_factory.cpp:336-2124; sdpa.cpp:259-275."""
    n = _ring_size(r)
    topo = _topo(r, default="Ring")
    q = _tensor(r)
    joint = _present(r, "joint_tensor_q", 3) or _present(r, "joint_q")
    logical_l = _arg(r, "logical_l", default=0) or 0
    jl = None
    jt = _tensor(r, "joint_tensor_q", 3) if joint else None
    if jt is not None:
        jl = jt["shape"][-2]
    jmode = (
        "no_joint"
        if not joint
        else ("sharded_joint" if (logical_l and jl is not None and jl < logical_l) else "replicated_joint")
    )
    causal = bool(_arg(r, "is_causal", default=False))
    balanced = bool(_arg(r, "is_balanced", default=False))
    split_fwd = topo == "Ring" and n > 2 and n % 2 == 0
    return (
        "RingJointSDPAMeshWorkloadFactory",
        topo,
        _rclass(topo, n),
        _axis_cls(r),
        jmode,
        "causal" if causal else "-",
        "balanced" if balanced else "-",
        "cross" if _arg(r, "is_cross", default=False) else "-",
        "sliding" if _present(r, "sliding_window_size") else "-",
        "dynamic_n" if _present(r, "dynamic_local_n") else "-",
        "split_forwarding" if split_fwd else "-",
    )


def _key_exp_ring_joint(r):
    """exp_ring_joint_sdpa: device_operation.cpp:44-333 (Ring, num_links==2)."""
    n = _ring_size(r)
    topo = _topo(r, default="Ring", downgrade=False)
    return (
        "ExpRingJointSDPAMeshWorkloadFactory",
        topo,
        _rclass(topo, n),
        _axis_cls(r),
        "links%d" % _links(r, 2),
        "joint" if _present(r, "joint_tensor_q", 3) else "-",
    )


def _key_sparse_ring(r):
    """sparse_ring_sdpa: device_operation.cpp:137-592, factory.cpp:207-778."""
    n = _ring_size(r)
    topo = _topo(r, default="Ring")
    return (
        "SparseRingSDPAMeshWorkloadFactory",
        topo,
        _rclass(topo, n),
        _axis_cls(r),
        "split_forwarding" if (topo == "Ring" and n > 2 and n % 2 == 0) else "-",
        "remote" if n > 1 else "local_only",
    )


def _key_ring_indexer(r):
    """ring_indexer_score_dsa: indexer_score_device_operation.cpp:422-428,1343-1400; factory.cpp:178,713."""
    a = _axis(r)
    n = _ring_size(r)
    topo = _topo(r, default="Ring")
    if a is None:
        topo = "Ring"  # forced internally on full mesh
    flags = tuple(
        k
        for k in (
            "seq_subshard_axis",
            "block_cyclic_sp_axis",
            "cache_batch_idx",
            "key_compression_ratio",
            "block_max_output",
        )
        if _present(r, k)
    )
    return (
        "RingIndexerScoreDsaMeshWorkloadFactory",
        "full_mesh(2D fabric)" if a is None else "axis",
        topo,
        _rclass(topo, n),
        "partial_readiness" if (topo == "Ring" and n > 2) else "-",
        flags,
    )


_KEYS = {
    "ttnn.all_gather": _key_all_gather,
    "ttnn.experimental.all_gather_async": _key_all_gather_async,
    "ttnn.experimental.high_bw_all_gather": _key_high_bw_all_gather,
    "ttnn.experimental.quasar.high_bw_all_gather": _key_high_bw_all_gather,
    "ttnn.reduce_scatter": _key_reduce_scatter,
    "ttnn.experimental.reduce_scatter_minimal_async": _key_rs_minimal_async,
    "ttnn.experimental.deepseek_moe_reduce_scatter": _key_deepseek_rs,
    "ttnn.all_reduce": lambda r: _key_all_reduce(r, False),
    "ttnn.experimental.all_reduce_async": lambda r: _key_all_reduce(r, True),
    "ttnn.experimental.llama_rs_matmul": _key_llama_rs,
    "ttnn.experimental.llama_reduce_scatter": _key_llama_rs,
    "ttnn.experimental.llama_reduce_scatter_create_heads": _key_llama_rs,
    "ttnn.experimental.llama_rs_create_heads": _key_llama_rs,  # python name (llama_reduce_scatter_create_heads_nanobind.cpp:55)
    "ttnn.experimental.all_gather_async_reversed": _key_all_gather_async,
    "ttnn.experimental.all_gather_concat": _key_ag_concat,
    "ttnn.experimental.all_gather_matmul_async": _key_agmm_async,
    "ttnn.experimental.reduce_scatter_minimal_direct": _key_rs_direct_op,
    "ttnn.experimental.llama_all_gather_matmul_async": _key_llama_agmm,
    "ttnn.experimental.all_gather_minimal_matmul_async": _key_agmm,
    "ttnn.experimental.strided_all_gather_minimal_matmul_async": _key_sagmm,
    "ttnn.experimental.matmul_reduce_scatter_async": _key_mmrs,
    "ttnn.experimental.matmul_reduce_scatter_prefill": _key_mmrs_prefill,
    "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async": _key_mmsrs,
    "ttnn.experimental.all_to_all_async_generic": _key_a2a_generic,
    "ttnn.all_to_all_dispatch": _key_a2a_dispatch,
    "ttnn.all_to_all_combine": _key_a2a_combine,
    "ttnn.experimental.all_to_all_dispatch_metadata": _key_a2a_dispatch_meta,
    "ttnn.experimental.selective_reduce_combine": _key_selective_combine,
    "ttnn.point_to_point": _key_p2p,
    "ttnn.experimental.send_async": _key_send_recv,
    "ttnn.experimental.recv_async": _key_send_recv,
    "ttnn.experimental.neighbor_pad_async": _key_neighbor_pad,
    "ttnn.mesh_partition": _key_mesh_partition,
    "ttnn.transformer.ring_joint_scaled_dot_product_attention": _key_ring_joint,
    "ttnn.transformer.exp_ring_joint_scaled_dot_product_attention": _key_exp_ring_joint,
    "ttnn.transformer.sparse_ring_sdpa": _key_sparse_ring,
    "ttnn.experimental.ring_indexer_score_dsa": _key_ring_indexer,
}
OPS = list(_KEYS)


def kernel_key(record) -> tuple:
    op = record.get("op")
    fn = _KEYS.get(op)
    if fn is None:
        return ("UNKNOWN_OP", op)
    try:
        return fn(record)
    except _Unresolved as e:
        return (UNRESOLVED, op, str(e))
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError) as e:
        return (UNRESOLVED, op, "%s: %s" % (type(e).__name__, e))


# --------------------------------------------------------------------------------------------
# shrink
# --------------------------------------------------------------------------------------------
# mesh policy per op:  "axis"   1-D along cluster_axis (other axis -> 1)
#                      "whole"  ring_size = all devices (MMRS)
#                      "exact"  device count is validated exactly -> only the other axis may shrink
#                      "fixed"  nothing may shrink (deepseek needs 8 on the axis)
# shape policy:        "gather" | "scatter" | "reduce" | "partition" | "same"  -> per-device shape search
#                      None   -> per-device shapes kept (coupled matmul/SDPA/MoE shapes); only tensors listed
#                               in _SCALE (dims that are ring_size multiples) are rescaled
_POLICY = {
    "ttnn.all_gather": ("axis", "gather", False),
    "ttnn.experimental.all_gather_async": ("axis", "gather", False),
    "ttnn.experimental.high_bw_all_gather": ("axis", "gather", False),
    "ttnn.experimental.quasar.high_bw_all_gather": ("axis", "gather", False),
    "ttnn.reduce_scatter": ("axis", "scatter", False),
    "ttnn.experimental.reduce_scatter_minimal_async": ("axis", "scatter", False),
    "ttnn.experimental.deepseek_moe_reduce_scatter": ("fixed", None, False),
    "ttnn.all_reduce": ("axis", "reduce", False),
    "ttnn.experimental.all_reduce_async": ("axis", "reduce", True),  # even only for the device op (buffer_tensor)
    "ttnn.experimental.llama_rs_matmul": ("exact", None, False),
    "ttnn.experimental.llama_reduce_scatter": ("exact", None, False),
    "ttnn.experimental.llama_reduce_scatter_create_heads": ("exact", None, False),
    "ttnn.experimental.llama_rs_create_heads": ("exact", None, False),
    "ttnn.experimental.all_gather_async_reversed": ("axis", "gather", False),
    "ttnn.experimental.all_gather_concat": ("exact", None, False),
    "ttnn.experimental.all_gather_matmul_async": ("axis", None, False),
    "ttnn.experimental.reduce_scatter_minimal_direct": ("axis", "scatter", False),
    "ttnn.experimental.llama_all_gather_matmul_async": ("exact", None, False),
    "ttnn.experimental.all_gather_minimal_matmul_async": ("axis", None, False),
    "ttnn.experimental.strided_all_gather_minimal_matmul_async": ("axis", None, False),
    "ttnn.experimental.matmul_reduce_scatter_async": ("whole", None, True),
    "ttnn.experimental.matmul_reduce_scatter_prefill": ("axis", None, False),
    "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async": ("axis", None, False),
    "ttnn.experimental.all_to_all_async_generic": ("axis", None, False),
    "ttnn.all_to_all_dispatch": ("axis", None, False),
    "ttnn.all_to_all_combine": ("axis", None, False),
    "ttnn.experimental.all_to_all_dispatch_metadata": ("axis", None, False),
    "ttnn.experimental.selective_reduce_combine": ("axis", None, False),
    "ttnn.point_to_point": ("p2p", "same", False),
    "ttnn.experimental.send_async": ("p2p_socket", "same", False),
    "ttnn.experimental.recv_async": ("p2p_socket", "same", False),
    "ttnn.experimental.neighbor_pad_async": ("axis", None, False),
    "ttnn.mesh_partition": ("axis", "partition", False),
    "ttnn.transformer.ring_joint_scaled_dot_product_attention": ("axis", None, False),
    "ttnn.transformer.exp_ring_joint_scaled_dot_product_attention": ("axis", None, False),
    "ttnn.transformer.sparse_ring_sdpa": ("axis", None, False),
    "ttnn.experimental.ring_indexer_score_dsa": ("axis", None, False),
}

# (locator, dim) whose extent is (per-device extent x ring_size): rescaled by n_new / n_old.
_SCALE = {
    "ttnn.transformer.ring_joint_scaled_dot_product_attention": [
        (("kw", "persistent_output_buffer_k"), -2),
        (("kw", "persistent_output_buffer_v"), -2),
    ],
    "ttnn.transformer.exp_ring_joint_scaled_dot_product_attention": [
        (("kw", "persistent_output_buffer_k"), -2),
        (("kw", "persistent_output_buffer_v"), -2),
    ],
    "ttnn.transformer.sparse_ring_sdpa": [
        (("kw", "persistent_output_buffer_k"), -2),
        (("kw", "persistent_output_buffer_v"), -2),
    ],
    "ttnn.experimental.ring_indexer_score_dsa": [(("arg", 1), -2)],  # gathered K = ring_size * k_local
    "ttnn.experimental.all_gather_minimal_matmul_async": [(("kw", "persistent_output_buffer"), -1)],
    "ttnn.experimental.strided_all_gather_minimal_matmul_async": [(("kw", "persistent_output_buffer"), -1)],
}
_SCALE_INT_KW = {
    "ttnn.transformer.ring_joint_scaled_dot_product_attention": ["logical_n"],
    "ttnn.transformer.exp_ring_joint_scaled_dot_product_attention": ["logical_n"],
}


def _iter_tensors(rec):
    """Yield (container, key, tensor_dict) for every tensor in args/kwargs/outs (tlist expanded)."""
    for cont in (rec.get("args") or [], rec.get("kwargs") or {}, rec.get("outs") or []):
        keys = range(len(cont)) if isinstance(cont, list) else list(cont)
        for k in keys:
            v = cont[k]
            if _is_t(v):
                yield cont, k, v
            elif isinstance(v, dict) and v.get("k") == "tlist":
                for i, x in enumerate(v.get("v") or []):
                    if _is_t(x):
                        yield v["v"], i, x


def _all_tensor_dicts(rec):
    return [t for _, _, t in _iter_tensors(rec)]


# Ops whose validate() lists the allowed dtypes and does not include MX formats (see ccl.md):
_MX_REJECT = {
    "ttnn.experimental.all_gather_minimal_matmul_async",  # bf16/bf8/bf4/fp32 only (device_operation.cpp:243-263)
    "ttnn.experimental.matmul_reduce_scatter_prefill",  # in bf16/bf8, w bf16/bf8/bf4 (device_operation.cpp:114-190)
    "ttnn.all_to_all_dispatch",  # BF16 RM (device_operation.cpp:22-74)
    "ttnn.all_to_all_combine",
    "ttnn.experimental.all_to_all_dispatch_metadata",
}


def _replace_bfp(rec, new_dtype):
    """bfp -> new_dtype; MX only on TILE tensors (RM bfp cannot exist anyway).  Returns #changed."""
    changed = 0
    for t in _all_tensor_dicts(rec):
        if t.get("dtype") in _BFP:
            if new_dtype.startswith("MX") and t.get("layout", "TILE") != "TILE":
                t["dtype"] = "BFLOAT16"
            else:
                t["dtype"] = new_dtype
            changed += 1
    for k, v in list((rec.get("kwargs") or {}).items()):
        if isinstance(v, dict) and v.get("k") == "dtype" and v.get("v") in _BFP:
            v["v"] = new_dtype
            changed += 1
    return changed


def _set_mesh(rec, shape, n, wraps):
    rec.setdefault("mesh", {})["shape"] = list(shape)
    c = rec.setdefault("ccl", {})
    c["ring_size"] = n
    c["wraps"] = bool(wraps)


def _mesh_candidates(r, policy):
    """[(mesh_shape, ring_size)] smallest first, for the record's topology class."""
    m = _mesh(r)
    a = _axis(r)
    op = r["op"]
    even_req = _POLICY[op][2] and (op != "ttnn.experimental.all_reduce_async" or _is_t(_raw(r, "buffer_tensor", 1)))
    n = _ring_size(r)
    if policy == "fixed":
        return []
    if policy in ("p2p", "p2p_socket"):
        return []  # handled separately
    if policy == "whole":
        topo = _topo(r, default="Ring")
        return [([1, tn], tn) for tn in _n_series(_rclass(topo, n, even_req), n)]
    if policy == "exact":
        if a is None:
            return []
        return [([n, 1] if a == 0 else [1, n], n)]
    # axis policy
    if a is None:
        if m[0] > 1 and m[1] > 1:
            # 2-D collective (axis None on a 2-D mesh): keep both axes, each shrunk to its class
            topo = _topo_str(_ccl(r).get("topology")) or "Linear"
            ws = bool(_ccl(r).get("wraps", any("galaxy" in s for s in _skus(r))))
            dims = []
            for ax in (0, 1):
                tcls = _rclass(
                    "Ring" if (ws and m[ax] > 2 and topo in ("Ring", "Torus")) else "Linear", m[ax], even_req
                )
                dims.append(_TARGET_N[tcls])
            return [(dims, dims[0] * dims[1])]
        topo = _topo(r, default="Linear")
        return [([1, tn], tn) for tn in _n_series(_rclass(topo, n, even_req), n)]
    topo = _topo(r, default="Ring" if _wires(r, a, n) else "Linear", downgrade=True)
    raw = _topo_str(_ccl(r).get("topology")) or _topo_str(_arg(r, "topology"))
    if raw == "Ring" and topo != "Ring":
        topo_cls = _rclass("Linear", n, even_req)  # downgraded ring: line class
    elif _KEYS.get(op) in (_key_sagmm, _key_mmsrs, _key_exp_ring_joint):
        topo_cls = _rclass(_topo(r, default="Ring", downgrade=False), n, even_req)
    else:
        topo_cls = _rclass(topo, n, even_req)
    if op == "ttnn.mesh_partition":
        topo_cls = "line3+" if n > 2 else "line2"  # no fabric traffic: only axis size > 1 matters
    if op == "ttnn.experimental.neighbor_pad_async" and n >= 2:
        topo_cls = "line2"  # first/last device are runtime args: 2 devices exercise both directions
    res = []
    series = _n_series(topo_cls, n)
    if op == "ttnn.mesh_partition":
        series = list(range(2, n + 1))
    for tn in series:
        if (
            op.endswith("exp_ring_joint_scaled_dot_product_attention") or _present(r, "sliding_window_size")
        ) and tn < 4:
            continue  # sliding window: ring 4|8; exp_ring tests skip sp<4
        shape = [tn, 1] if a == 0 else [1, tn]
        if op == "ttnn.experimental.all_gather_minimal_matmul_async" and _present(r, "persistent_weight_buffer"):
            shape = [tn, tn]  # FSDP: other axis must equal ring size (device_operation.cpp:343-366)
        if op == "ttnn.experimental.neighbor_pad_async":
            dims = _arg(r, "dim", 1)
            if isinstance(dims, list) and len(dims) == 2:
                shape = [max(2, min(m[0], tn)), max(2, min(m[1], tn))]
        res.append((shape, tn))
    return res


def _halving_chain(v, unit, keep_unaligned=True):
    """[v, v/2, ...] staying a multiple of `unit`; unaligned (v % unit) values are kept as-is."""
    if v % unit != 0:
        return [v]
    out = [v]
    while out[-1] % (2 * unit) == 0 and out[-1] // 2 >= unit:
        out.append(out[-1] // 2)
    if out[-1] != unit:
        out.append(unit)  # a single unit (one tile / aligned row) is always a legal extent
    return out


def _dim_chain(t, i, unit_last, scale_div=None):
    """Candidate extents for dim i, smallest first."""
    s = t["shape"]
    rank = len(s)
    tile = t.get("layout", "TILE") == "TILE"
    if i >= rank - 2 and tile:
        unit = 32
    elif i == rank - 1:
        unit = unit_last
    else:
        unit = 1
    v = s[i]
    if scale_div:  # scatter dim: per-device output extent chain x n_new
        n_old, n_new = scale_div
        if v % n_old:
            return [v]
        per = v // n_old
        ch = _halving_chain(per, unit)
        return [c * n_new for c in reversed(ch)]
    ch = _halving_chain(v, unit)
    if unit == 1 and i < rank - 2 and v > 1:
        ch = sorted(set(ch + [1]), reverse=True)
    return list(reversed(ch))


def _reshard(t):
    """Rewrite a sharded mem spec for the (shrunk) shape onto <= 2 cores."""
    m = t.get("mem") or {}
    lay = m.get("layout", "INTERLEAVED")
    if lay in ("INTERLEAVED", None) or lay == "ND_SHARDED":
        return
    s = _padded(t)
    H = math.prod(s[:-1])
    W = s[-1]
    orient = (m.get("shard") or {}).get("orientation", "ROW_MAJOR")
    if lay == "WIDTH_SHARDED":
        c = 2 if (W // 32) % 2 == 0 else 1
        m["shard"] = {"grid": [[0, 0, c - 1, 0]], "shape": [H, W // c], "orientation": orient}
    elif lay == "HEIGHT_SHARDED":
        c = 2 if (H // 32) % 2 == 0 and H >= 64 else 1
        m["shard"] = {"grid": [[0, 0, 0, c - 1]], "shape": [H // c, W], "orientation": orient}
    else:  # BLOCK
        m["shard"] = {"grid": [[0, 0, 0, 0]], "shape": [H, W], "orientation": orient}
    t["mem"] = m


def _op_dim(r):
    """Gather/scatter dim: ccl.dim, else kwarg dim, else the positional slot of the op."""
    d = _ccl(r).get("dim")
    if d is None:
        d = _arg(r, "dim")
    if d is None:
        args = r.get("args") or []
        for pos in (1, 2):
            if pos < len(args):
                v = _dec(args[pos])
                if isinstance(v, int) and not isinstance(v, bool):
                    return v
        return -1
    return d if isinstance(d, int) else None


def _shape_variant(r0, rec, level, n_old, n_new, mode):
    """Apply level-`level` shrink (0 = smallest) to the primary tensor; re-derive related tensors."""
    t0 = _tensor(r0)
    if t0 is None:
        return False
    rank = len(t0["shape"])
    if mode in ("gather", "scatter", "partition"):
        opdim = _op_dim(r0)
        if not isinstance(opdim, int):
            return False
        opdim = _norm_dim(opdim, rank)
    else:
        opdim = None
    unit_last = 32 if t0.get("layout") == "TILE" else max(1, int(64 // _ESIZE.get(t0.get("dtype"), 2)))
    if mode == "reduce":
        opdim = None
    chains = []
    for i in range(rank):
        sd = (n_old, n_new) if (mode in ("scatter", "partition") and i == opdim) else None
        chains.append(_dim_chain(t0, i, unit_last, sd))
    lv = level if isinstance(level, list) else [level] * rank
    new_shape = [ch[min(lv[i], len(ch) - 1)] for i, ch in enumerate(chains)]
    if mode == "reduce":
        # keep at least n_new pages somewhere so the RS+AG path stays available
        pass
    old = list(t0["shape"])
    # derive related tensors by their relation to the old primary shape
    for cont, k, t in _iter_tensors(rec):
        s = list(t["shape"])
        if len(s) != rank:
            continue
        rel = None
        if s == old:
            rel = "same"
        elif opdim is not None and all(s[i] == old[i] for i in range(rank) if i != opdim):
            if s[opdim] == old[opdim] * n_old:
                rel = "x_n"
            elif n_old and old[opdim] % n_old == 0 and s[opdim] == old[opdim] // n_old:
                rel = "div_n"
        if rel is None:
            continue
        ns = list(new_shape)
        if rel == "x_n":
            ns[opdim] = new_shape[opdim] * n_new
        elif rel == "div_n":
            if new_shape[opdim] % n_new:
                return False
            ns[opdim] = new_shape[opdim] // n_new
        t["shape"] = ns
        _reshard(t)
    for _, _, t in _iter_tensors(rec):
        _reshard(t) if t.get("mem") and t["mem"].get("layout") not in ("INTERLEAVED", None) and t[
            "shape"
        ] != old else None
    for v in (rec.get("kwargs") or {}).values():
        if isinstance(v, dict) and v.get("k") == "mem" and v.get("layout") not in ("INTERLEAVED", None, "ND_SHARDED"):
            pass  # output mem kwarg: reshard against the derived output if present
    return [len(c) for c in chains]


_MOE = {
    # op: (mapping tensor locator, [(locator, dim) scaled by axis devices])
    "ttnn.all_to_all_dispatch": (("arg", 2), [("outs", 0, "concat")]),
    "ttnn.all_to_all_combine": (("arg", 2), [(("arg", 0), 1), (("arg", 1), 1)]),
    "ttnn.experimental.all_to_all_dispatch_metadata": (("kw", "expert_mapping_tensor"), []),
    "ttnn.experimental.selective_reduce_combine": (None, []),
}


def _loc(rec, loc):
    kind, name = loc
    if kind == "kw":
        return (rec.get("kwargs") or {}).get(name)
    lst = rec.get("args") or [] if kind == "arg" else rec.get("outs") or []
    return lst[name] if name < len(lst) else None


def _rescale_moe(rec, op, n_old, n_new, tot_old, tot_new):
    """Keep experts-per-device constant: E' = E * D'/D; mapping [.., E, D] -> [.., E', D'];
    token dims that are (tokens x axis devices) scale by n'/n.  Returns False if not integral."""
    mloc, scaled = _MOE[op]
    if mloc is not None:
        mt = _loc(rec, mloc)
        if _is_t(mt):
            s = mt["shape"]
            if s[-1] == tot_old:  # [1,1,E,D] (all_to_all_dispatch / combine)
                if (s[-2] * tot_new) % tot_old:
                    return False
                s[-2] = s[-2] * tot_new // tot_old
                s[-1] = tot_new
            elif s[0] == tot_old:  # [D, E] (dispatch_metadata)
                if (s[1] * tot_new) % tot_old:
                    return False
                s[0], s[1] = tot_new, s[1] * tot_new // tot_old
    for item in scaled:
        if item[-1] == "concat":
            t = _loc(rec, ("outs", item[1]))
            dim = int(_arg(rec, "output_concat_dim", default=1))
        else:
            t, dim = _loc(rec, item[0]), item[1]
        if _is_t(t):
            if (t["shape"][dim] * n_new) % n_old:
                return False
            t["shape"][dim] = t["shape"][dim] * n_new // n_old
    return True


def _rescale_coupled(rec, op, n_old, n_new, tot_old=None, tot_new=None):
    if op in _MOE and tot_old and tot_new and tot_old != tot_new:
        if not _rescale_moe(rec, op, n_old, n_new, tot_old, tot_new):
            return False
    if op == "ttnn.experimental.all_to_all_async_generic":
        # input[out_dim] % num_devices == 0 (all_to_all_async_generic_device_operation.cpp:144-148)
        t, o = _tensor(rec), _arg(rec, "out_dim")
        if t is not None and isinstance(o, int) and t["shape"][o] % n_new:
            return False
    if n_old == n_new:
        return True
    for (kind, name), dim in _SCALE.get(op, []):
        v = (
            (rec.get("kwargs") or {}).get(name)
            if kind == "kw"
            else ((rec.get("args") or [])[name] if len(rec.get("args") or []) > name else None)
        )
        if _is_t(v):
            s = v["shape"]
            if (s[dim] * n_new) % n_old:
                return False
            s[dim] = s[dim] * n_new // n_old
    for name in _SCALE_INT_KW.get(op, []):
        v = (rec.get("kwargs") or {}).get(name)
        if isinstance(v, dict) and v.get("k") == "lit" and isinstance(v.get("v"), int):
            v["v"] = v["v"] * n_new // n_old
    return True


def _note(rec, msg):
    rec["notes"] = ((rec.get("notes") or "") + " | shrink: " + msg).lstrip(" |")


def _p2p_shrink(r, rec):
    s = _arg(r, "sender_coord", 1)
    d = _arg(r, "receiver_coord", 2)
    key0 = kernel_key(r)
    if key0[0] == "SendReceive:local_copy":
        cands = [([1, 2], [0, 0], [0, 0])]
    elif key0[3] == "wrap":
        cands = [([1, 3], [0, 0], [0, 2])]
    else:
        cands = [([1, 2], [0, 0], [0, 1]), ([2, 1], [0, 0], [1, 0])]
    for shape, sc, dc in cands:
        c = copy.deepcopy(rec)
        c["mesh"]["shape"] = shape
        c.setdefault("ccl", {})["ring_size"] = max(shape)
        c["ccl"]["wraps"] = key0[0] != "SendReceive:local_copy" and key0[3] == "wrap"
        for nm, pos, val in (("sender_coord", 1, sc), ("receiver_coord", 2, dc)):
            if "sender_coord" in (c.get("kwargs") or {}) or "receiver_coord" in (c.get("kwargs") or {}):
                c["kwargs"][nm] = {"k": "lit", "v": val}
            elif len(c.get("args") or []) > pos:
                c["args"][pos] = {"k": "lit", "v": val}
        if kernel_key(c) == key0:
            return c
    return None


def _shrink_impl(record) -> dict:
    r = record
    out = copy.deepcopy(record)
    op = r.get("op")
    key0 = kernel_key(r)
    if key0[0] in (UNRESOLVED, "UNKNOWN_OP"):
        if _replace_bfp(out, "BFLOAT16" if op in _MX_REJECT else "MXFP8_E4M3"):
            _note(out, "key %s; mesh/shapes unchanged; bfp replaced (key effect unknown)" % key0[0])
        else:
            _note(out, "key %s; unchanged" % key0[0])
        return out
    mesh_pol, shape_pol, _even = _POLICY[op]
    if key0[0] == "LlamaShardedMeshWorkloadFactory":
        mesh_pol, shape_pol = "exact", None  # exact llama shapes: output shard = ring_size x input shard
    if op == "ttnn.experimental.all_reduce_async" and key0[0] == "AllReduceAsyncMeshWorkloadFactory":
        shape_pol = None  # width-sharded buffer/output shard volumes are coupled to ring_size

    # ---- candidate meshes -------------------------------------------------------------
    base_variants = []
    if mesh_pol in ("p2p", "p2p_socket"):
        c = _p2p_shrink(r, out) if mesh_pol == "p2p" else None
        if mesh_pol == "p2p_socket":
            c = copy.deepcopy(out)
            c.setdefault("mesh", {})["shape"] = [1, 2]
            c.setdefault("ccl", {})["ring_size"] = 2
        base_variants.append((c if c is not None else copy.deepcopy(out), 2, 2))
    else:
        n_old = _ring_size(r)
        for shape, n_new in _mesh_candidates(r, mesh_pol):
            c = copy.deepcopy(out)
            a = _axis(r)
            topo_raw = _topo_str(_ccl(r).get("topology")) or _topo_str(_arg(r, "topology"))
            wraps = _wires(r, a, n_old) and n_new > 2
            if mesh_pol == "whole":
                wraps = _wires(r, 1, n_old) and n_new > 2
            if mesh_pol == "axis" and a is None and len(shape) == 2 and shape[0] > 1 and shape[1] > 1:
                wraps = bool(_ccl(r).get("wraps", any("galaxy" in s for s in _skus(r)))) and min(shape) > 2
            _set_mesh(c, shape, n_new, wraps)
            if topo_raw is not None and "topology" not in _ccl(c):
                c["ccl"]["topology"] = topo_raw
            if not _rescale_coupled(c, op, n_old, n_new, _mesh(r)[0] * _mesh(r)[1], shape[0] * shape[1]):
                continue
            base_variants.append((c, n_old, n_new))
        n_old = _ring_size(r)
        base_variants.append((copy.deepcopy(out), n_old, n_old))  # mesh unchanged fallback

    # ---- per-device shapes + dtype ----------------------------------------------------
    nl0 = _links(r)
    for base, n_old, n_new in base_variants:
        dtype_modes = ["BFLOAT16"] if op in _MX_REJECT else ["MXFP8_E4M3", "BFLOAT16"]  # bfp never survives
        for dmode in dtype_modes:
            for links_try in [min(nl0, 2), nl0] if nl0 > 2 else [nl0]:
                b = copy.deepcopy(base)
                if links_try != nl0:
                    b.setdefault("ccl", {})["num_links"] = links_try
                    if "num_links" in (b.get("kwargs") or {}):
                        b["kwargs"]["num_links"] = {"k": "lit", "v": links_try}
                if dmode is not None:
                    _replace_bfp(b, dmode)
                levels = 1
                if shape_pol is not None and shape_pol != "same" or (shape_pol == "same" and _tensor(r) is not None):
                    mode = shape_pol if shape_pol != "same" else "gather_same"
                    tries = []
                    probe = copy.deepcopy(b)
                    smode = mode if mode != "gather_same" else "gather"
                    lens = _shape_variant(r, probe, 0, n_old, n_new, smode) or []
                    nlev = max(lens) if lens else 0

                    def _mk(levels):
                        c = copy.deepcopy(b)
                        return c if _shape_variant(r, c, levels, n_old, n_new, smode) is not False else None

                    for lvl in range(nlev):
                        c = _mk(lvl)
                        if c is None or kernel_key(c) != key0:
                            continue
                        # coordinate descent: shrink each dim further while the key holds
                        levels = [min(lvl, L - 1) for L in lens]
                        for i in range(len(levels)):
                            while levels[i] > 0:
                                trial = list(levels)
                                trial[i] -= 1
                                cc = _mk(trial)
                                if cc is None or kernel_key(cc) != key0:
                                    break
                                levels, c = trial, cc
                        tries.append(c)
                        break
                    tries.append(b)
                else:
                    tries = [b]
                for c in tries:
                    if kernel_key(c) == key0:
                        msgs = []
                        if _mesh(c) != _mesh(r):
                            msgs.append("mesh %s->%s ring %s->%s" % (_mesh(r), _mesh(c), n_old, n_new))
                            if op in _MOE:
                                msgs.append("MoE shapes rescaled (experts/device kept; regenerate index values < E')")
                        had_bfp = any(t.get("dtype") in _BFP for t in _all_tensor_dicts(r))
                        if had_bfp and dmode == "MXFP8_E4M3":
                            msgs.append("bfp->MXFP8_E4M3 (MX acceptance of this op not verified on device)")
                        elif had_bfp and dmode == "BFLOAT16":
                            why = "op rejects MX dtypes" if op in _MX_REJECT else "MXFP8_E4M3 changed the key"
                            msgs.append("bfp->BFLOAT16 (%s)" % why)
                        if shape_pol is None:
                            msgs.append("per-device shapes kept (coupled op)")
                        if _mesh(c) == _mesh(r) and mesh_pol not in ("p2p", "p2p_socket"):
                            msgs.append("mesh kept (%s)" % mesh_pol)
                        _note(c, "; ".join(msgs) or "no change possible")
                        return c
    if any(t.get("dtype") in _BFP for t in _all_tensor_dicts(r)):
        # Quasar has no block-float formats: replace anyway and flag that the key moved.
        dm = "BFLOAT16" if op in _MX_REJECT else "MXFP8_E4M3"
        _replace_bfp(out, dm)
        if kernel_key(out) != key0 and dm != "BFLOAT16":
            out2 = copy.deepcopy(record)
            _replace_bfp(out2, "BFLOAT16")
            if kernel_key(out2) == key0:
                _note(out2, "bfp->BFLOAT16 (MXFP8_E4M3 changed the key); mesh/shapes unchanged")
                return out2
            dm = "BFLOAT16"
            out = out2
        out["key_changed_by_dtype"] = True
        _note(out, "bfp->%s CHANGES the kernel key (%s); mesh/shapes unchanged" % (dm, kernel_key(out)[0]))
    else:
        _note(out, "no smaller variant keeps the key; unchanged")
    return out


# --------------------------------------------------------------------------------------------
# core-grid fitting (Quasar compute grid 8x4): galaxy records name scattered / tall L1 shard grids
# --------------------------------------------------------------------------------------------
_QGRID = (8, 4)
# llama_specific::get_custom_cores (llama_common.cpp:9-26) hard-codes the fabric worker cores
# {(5,3),(6,3)} then {(2,8),(3,8)}; <= 2 workers stay inside 8x4. Keep those two free of remapped cores.
_LLAMA_CUSTOM = [(5, 3), (6, 3)]
_LLAMA_OPS = {
    "ttnn.experimental.llama_rs_matmul",
    "ttnn.experimental.llama_reduce_scatter",
    "ttnn.experimental.llama_rs_create_heads",
    "ttnn.experimental.llama_reduce_scatter_create_heads",
    "ttnn.experimental.all_gather_concat",
}


def _grid_cores(grid):
    out = []
    for x0, y0, x1, y1 in grid:
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                out.append((x, y))
    return out


def _cores_to_grid(cores):
    """Row runs of horizontally adjacent cores, in order."""
    out = []
    for x, y in cores:
        if out and out[-1][3] == y and out[-1][1] == y and out[-1][2] + 1 == x:
            out[-1][2] = x
        else:
            out.append([x, y, x, y])
    return out


def _grid_refs(rec, outs=False):
    """Every L1 shard grid (shard dicts) and range-list cfg field the runtime builds from the record (args, kwargs;
    with outs=True the recorded output specs, which are only compared, never built): [(holder, key)]."""
    refs = []

    def visit(v):
        if isinstance(v, list):
            for x in v:
                visit(x)
            return
        if not isinstance(v, dict):
            return
        if v.get("k") == "cfg":
            for fn, f in (v.get("fields") or {}).items():
                if (
                    fn in ("hop_cores", "sub_core_grids", "core_grid")
                    and isinstance(f, list)
                    and f
                    and isinstance(f[0], list)
                ):
                    refs.append((v["fields"], fn))
            return
        sh = v.get("shard")
        if (
            isinstance(sh, dict)
            and v.get("buffer") == "L1"
            and isinstance(sh.get("grid"), list)
            and sh["grid"]
            and isinstance(sh["grid"][0], list)
        ):
            refs.append((sh, "grid"))
        for x in v.values():
            visit(x)

    visit(rec.get("outs") or [] if outs else [rec.get("args") or [], rec.get("kwargs") or {}])
    return refs


def _fits_q(grid):
    return all(x1 < _QGRID[0] and y1 < _QGRID[1] for _, _, x1, y1 in grid)


def _out_shape_for_mem(rec, name):
    """Output tensor shape behind an output memory_config kwarg, where the op makes it derivable."""
    op = rec.get("op")
    t = _tensor(rec)
    if t is None:
        return None
    s = list(t["shape"])
    n = _ring_size(rec)
    if op in (
        "ttnn.experimental.llama_rs_create_heads",
        "ttnn.experimental.llama_reduce_scatter_create_heads",
    ) and name in ("memory_config", "qkv_memory_config"):
        # q: [1, sticks/device, num_heads, head_dim]; head_dim = 128 (input width / ring / (nh + 2*nkv))
        nh = _arg(rec, "num_heads", default=8)
        return [1, s[-2] // n, nh, 128]
    if name == "memory_config" and op in (
        "ttnn.experimental.reduce_scatter_minimal_async",
        "ttnn.experimental.all_gather_async",
    ):
        d = _op_dim(rec)
        if isinstance(d, int):
            d = _norm_dim(d, len(s))
            if op.endswith("all_gather_async"):
                s[d] *= n
                return s
            if s[d] % n == 0:
                s[d] //= n
                return s
    if op == "ttnn.experimental.all_to_all_async_generic" and name == "memory_config":
        i, o = _arg(rec, "in_dim"), _arg(rec, "out_dim")
        if isinstance(i, int) and isinstance(o, int) and s[o] % n == 0:  # device_operation.cpp:250-252
            s[i] *= n
            s[o] //= n
            return s
    return None


def _trim_overprovisioned(rec):
    """Output mem kwargs whose shard grid holds more cores than the output has shards: keep the first k."""
    for name, v in (rec.get("kwargs") or {}).items():
        if not (isinstance(v, dict) and v.get("k") == "mem" and v.get("buffer") == "L1"):
            continue
        sh = v.get("shard") or {}
        if not isinstance(sh.get("grid"), list) or _fits_q(sh["grid"]):
            continue
        shape = _out_shape_for_mem(rec, name)
        if shape is None or not sh.get("shape"):
            continue
        p = _padded({"shape": shape, "layout": "TILE"})
        H, W = math.prod(p[:-1]), p[-1]
        lay = v.get("layout")
        if lay == "HEIGHT_SHARDED":
            need = -(-H // sh["shape"][0])
        elif lay == "WIDTH_SHARDED":
            need = -(-W // sh["shape"][1])
        else:
            continue
        cores = _grid_cores(sh["grid"])
        if need < len(cores):
            sh["grid"] = _cores_to_grid(cores[:need])


def _fit_grids(rec):
    """Remap every core outside 8x4 onto free cores inside it. One core map for the whole record, so
    shard counts, shard shapes, subset / disjointness relations between grids (output-in-buffer,
    packet-worker vs matmul vs hop cores) are all preserved. Returns False if the record needs more
    distinct cores than 8x4 offers."""
    refs = _grid_refs(rec)
    if all(_fits_q(h[k]) for h, k in refs):
        return True
    before = [json.dumps(h[k]) for h, k in refs]
    _trim_overprovisioned(rec)
    refs = _grid_refs(rec)
    used = []
    for h, k in refs:
        for c in _grid_cores(h[k]):
            if c not in used:
                used.append(c)
    inside = {c for c in used if c[0] < _QGRID[0] and c[1] < _QGRID[1]}
    reserved = set()
    if rec.get("op") in _LLAMA_OPS or _arg(rec, "use_optimal_ccl_for_llama", default=False):
        reserved = {c for c in _LLAMA_CUSTOM if c not in inside}
    free = [
        (x, y) for y in range(_QGRID[1]) for x in range(_QGRID[0]) if (x, y) not in inside and (x, y) not in reserved
    ]
    outside = [c for c in used if c not in inside]
    if len(outside) > len(free):
        return False
    cmap = {c: c for c in inside}
    cmap.update(zip(outside, free))
    remapped = {}
    for b, (h, k) in zip(before, refs):
        h[k] = _cores_to_grid([cmap[c] for c in _grid_cores(h[k])])
        remapped[b] = h[k]
    for h, k in _grid_refs(rec, outs=True):  # recorded output specs follow the kwarg they came from
        g = remapped.get(json.dumps(h[k]))
        if g is not None:
            h[k] = copy.deepcopy(g)
        elif all(c in cmap for c in _grid_cores(h[k])):
            h[k] = _cores_to_grid([cmap[c] for c in _grid_cores(h[k])])
    return True


def _kw_or_arg(rec, name, pos):
    kw = rec.get("kwargs") or {}
    if name in kw:
        return kw[name]
    a = rec.get("args") or []
    return a[pos] if pos is not None and pos < len(a) else None


def _first_cores(grid, k):
    return _cores_to_grid(_grid_cores(grid)[:k])


def _set_ws(t_or_mem, width, cores_grid):
    """Width-sharded tensor / mem: new last-dim width (tensors only) and shard grid; shard shape kept."""
    if t_or_mem.get("k") == "t":
        t_or_mem["shape"][-1] = width
        m = t_or_mem["mem"]
    else:
        m = t_or_mem
    m["shard"]["grid"] = copy.deepcopy(cores_grid)


def _sync_outs(rec, pairs):
    """pairs: [(old_width, new_width, mem dict)] -> recorded outs of that width follow the new spec."""
    for o in rec.get("outs") or []:
        if not _is_t(o):
            continue
        for old_w, new_w, mem in pairs:
            if o["shape"][-1] == old_w:
                o["shape"][-1] = new_w
                if mem is not None:
                    o["mem"] = {k: copy.deepcopy(v) for k, v in mem.items() if k != "k"}
                break


def _ws_shard_w(x):
    m = x["mem"] if x.get("k") == "t" else x
    return ((m.get("shard") or {}).get("shape") or [None, None])[1]


def _shape_llama_all_reduce(rec):
    """all_reduce_async (two_phase): input / output width-sharded on the same cores, buffer_tensor on the same cores
    with shard volume >= ring x output shard (device_operation.cpp:72-96). Two cores, shard shapes kept."""
    t, buf, om = _tensor(rec), _kw_or_arg(rec, "buffer_tensor", 1), (rec.get("kwargs") or {}).get("memory_config")
    if not (_is_t(buf) and isinstance(om, dict) and _sharded(t) and om.get("shard")):
        return False
    C = 2
    w_old, isw, bsw = t["shape"][-1], _ws_shard_w(t), _ws_shard_w(buf)
    g = _first_cores(t["mem"]["shard"]["grid"], C)
    _set_ws(t, C * isw, g)
    _set_ws(om, None, g)
    _set_ws(buf, C * bsw, g)
    _sync_outs(rec, [(w_old, C * isw, om)])
    return True


def _shape_llama_rs(rec):
    """llama_reduce_scatter: one input shard per device (ncores_input = ring_size), output = width / ring on
    ceil(width / ring / out_shard_w) cores (llama_reduce_scatter_program_factory.cpp:360-369)."""
    t, om = _tensor(rec), (rec.get("kwargs") or {}).get("memory_config")
    n = _ring_size(rec)
    if not (_sharded(t) and isinstance(om, dict) and om.get("shard")):
        return False
    w_old, isw, osw = t["shape"][-1], _ws_shard_w(t), _ws_shard_w(om)
    _set_ws(t, n * isw, _first_cores(t["mem"]["shard"]["grid"], n))
    _set_ws(om, None, _first_cores(om["shard"]["grid"], -(-isw // osw)))
    _sync_outs(rec, [(w_old // n, isw, om)])
    return True


def _shape_llama_rs_matmul(rec):
    """llama_rs_matmul: gather_in0 1D matmul on a C-core ring (in0 / mm output on the same C cores, K = C x in0
    shard width, N = C x per_core_N tiles) feeding llama_reduce_scatter (C == ring_size: one mm-output shard per
    device). Weights stay DRAM width-sharded with the recorded shard width."""
    a = rec.get("args") or []
    kw = rec.get("kwargs") or {}
    t, w = _tensor(rec), (a[1] if len(a) > 1 else None)
    mm_mem, rs_mem, pc = kw.get("memory_config_mm"), kw.get("memory_config_rs"), kw.get("program_config")
    if not (_is_t(w) and isinstance(mm_mem, dict) and isinstance(rs_mem, dict) and isinstance(pc, dict)):
        return False
    f = pc.get("fields") or {}
    n = _ring_size(rec)
    C = n
    isw, osw, rsw = _ws_shard_w(t), _ws_shard_w(mm_mem), _ws_shard_w(rs_mem)
    if osw != int(f.get("per_core_N", 0)) * 32 or isw % 32 or int(f.get("in0_block_w", 1)) * 32 > isw:
        return False
    N_old, K, N = w["shape"][-1], C * isw, C * osw
    g = _first_cores(t["mem"]["shard"]["grid"], C)
    _set_ws(t, K, g)
    _set_ws(mm_mem, None, g)
    for wt in (w, kw.get("second_weight_tensor")):
        if _is_t(wt):
            wsw = _ws_shard_w(wt)
            if not wsw or N % wsw:
                return False
            wt["shape"][-2], wt["shape"][-1] = K, N
            wt["mem"]["shard"]["shape"] = [K, wsw]
            wt["mem"]["shard"]["grid"] = [[0, 0, N // wsw - 1, 0]]
    _set_ws(rs_mem, None, _first_cores(rs_mem["shard"]["grid"], -(-(N // n) // rsw)))
    f["compute_with_storage_grid_size"] = [C, 1]
    _sync_outs(rec, [(N_old, N, mm_mem), (N_old // n, N // n, rs_mem)])
    return True


_SHAPE_FOR_GRID = {
    "ttnn.experimental.all_reduce_async": _shape_llama_all_reduce,
    "ttnn.experimental.llama_reduce_scatter": _shape_llama_rs,
    "ttnn.experimental.llama_rs_matmul": _shape_llama_rs_matmul,
}


# all_gather_concat validates its input on cores (1,0)-(3,1) + (1,2)-(2,2) and multicasts a semaphore to hard-coded
# galaxy ranges (5,9)-(6,9), (5,0)-(6,2), (5,4)-(6,7) (all_gather_concat_program_factory.cpp:38-49,
# all_gather_concat_device_operation.cpp:46-53): rows 4-9 are required, no 8x4 placement exists.
_GALAXY_FIXED = {"ttnn.experimental.all_gather_concat"}


def shrink(record) -> dict:
    out = _shrink_impl(record)
    if not _grid_refs(out) or all(_fits_q(h[k]) for h, k in _grid_refs(out)):
        return out
    if record.get("op") in _GALAXY_FIXED:
        _note(out, "cannot fit 8x4: op hard-codes galaxy cores up to row 9 (semaphore mcast ranges, fixed input grid)")
        return out
    key0 = kernel_key(record)
    c = copy.deepcopy(out)
    if _fit_grids(c) and kernel_key(c) == key0:
        _note(c, "core grids remapped into 8x4 (shard counts/shapes kept)")
        return c
    fn = _SHAPE_FOR_GRID.get(record.get("op"))
    c = copy.deepcopy(out)
    if fn is not None and fn(c) and _fit_grids(c) and kernel_key(c) == key0:
        _note(c, "sharded widths cut to a few cores per device, grids remapped into 8x4 (%s)" % fn.__name__)
        return c
    _note(out, "cannot fit 8x4: record needs more distinct shard/hop cores than 8x4 has")
    return out


# --------------------------------------------------------------------------------------------
# fused CCL + compute ops: compute grid at (0,0), CCL workers placed from a *_core_grid_offset
# (ccl_common.cpp:404-471 try_choose_worker_cores: device worker grid walked row- or column-major,
# each core shifted by the offset). Shrink both into the 8x4 Quasar grid, disjoint.
# --------------------------------------------------------------------------------------------
def _kwv(rec, name, default=None):
    v = (rec.get("kwargs") or {}).get(name)
    return v.get("v", default) if isinstance(v, dict) and v.get("k") == "lit" else default


def _cfg_f(rec, name):
    v = (rec.get("kwargs") or {}).get(name)
    return v.get("fields") if isinstance(v, dict) and v.get("k") == "cfg" else None


def _place(rec, cfg_name, off_name, workers, col_major, grid_xy):
    """Compute grid [gx, gy] at (0,0); CCL workers from the offset just past it (row-major: below it,
    column-major: right of it). False if the workers do not fit the 8x4 grid."""
    gx, gy = grid_xy
    if col_major:
        off = [gx, 0]
        if -(-workers // _QGRID[1]) > _QGRID[0] - gx:
            return False
    else:
        off = [0, gy]
        if -(-workers // _QGRID[0]) > _QGRID[1] - gy:
            return False
    _cfg_f(rec, cfg_name)["compute_with_storage_grid_size"] = [gx, gy]
    rec["kwargs"][off_name] = {"k": "lit", "v": off}
    return True


def _fit_ring_sdpa(rec):
    """ring_joint_sdpa / sparse_ring_sdpa: SDPA grid must not overlap the gather workers
    (ring_joint_sdpa_device_operation.cpp:657-667, sparse_ring_sdpa_device_operation.cpp:176-186);
    the ring gather takes num_links x 2 directions workers (ring_attention_all_gather_async_..._program_factory.cpp:894),
    sparse adds one balance core (sparse_ring_sdpa_program_factory.cpp:266-285)."""
    if _cfg_f(rec, "program_config") is None:
        return False
    sparse = rec.get("op") == "ttnn.transformer.sparse_ring_sdpa"
    workers = 2 * _links(rec) + (1 if sparse else 0)
    col = bool(_kwv(rec, "use_column_major_ccl", False))
    if sparse:
        _shrink_sparse_ring_shapes(rec)
    return _place(rec, "program_config", "ccl_core_grid_offset", workers, col, (1, 2) if col else (2, 1))


def _shrink_sparse_ring_shapes(rec):
    """[1, H, N_local, D] q/k/v -> [1, 2, 128, D] (2 heads x 2 64-token blocks: 4 Q blocks over the 2 SDPA
    cores); block_mask [1, H, nb_pad, n*nb_pad], block_counts [1, 1, 1, n*nb_pad] with nb_pad =
    round_up(ceil(N_local/64), 32) (sparse_ring_sdpa_device_operation.cpp:318-346); gathered K/V
    [1, H, n*N_local, D]; logical_n = n*N_local; k_chunk a 64-multiple <= N_local."""
    args = rec.get("args") or []
    if len(args) < 3 or not all(_is_t(a) for a in args[:3]):
        return
    n = _ring_size(rec)
    H, N = 2, 128
    D = args[0]["shape"][3]
    for a in args[:3]:
        a["shape"] = [1, H, N, D]
    nb_pad = -(-(-(-N // 64)) // 32) * 32
    kw = rec["kwargs"]
    for name, shape in (
        ("block_mask", [1, H, nb_pad, n * nb_pad]),
        ("block_counts", [1, 1, 1, n * nb_pad]),
        ("persistent_output_buffer_k", [1, H, n * N, D]),
        ("persistent_output_buffer_v", [1, H, n * N, D]),
    ):
        if _is_t(kw.get(name)):
            kw[name]["shape"] = shape
    if isinstance(_kwv(rec, "logical_n"), int):
        kw["logical_n"] = {"k": "lit", "v": n * N}
    pc = _cfg_f(rec, "program_config")
    if pc is not None and isinstance(pc.get("k_chunk_size"), int):
        pc["k_chunk_size"] = min(pc["k_chunk_size"], N)
    outs = rec.get("outs") or []
    if outs and _is_t(outs[0]):
        outs[0]["shape"] = [1, H, N, D]
    _note(
        rec, "sparse_ring_sdpa shapes -> H=%d N_local=%d (block_mask/counts/gathered K,V/logical_n rescaled)" % (H, N)
    )


def _fit_sagmm(rec):
    """strided_all_gather_minimal_matmul_async: mux/workers num_links x (nwpl+1) x 2 directions plus 2 matmul-signal
    aggregators, all from the offset, row-major (strided_all_gather_async program factory :402-476). Matmul grid
    [2,1] (Quasar accepts 1xN minimal_matmul grids, minimal_matmul_device_operation.cpp:381-390; WH/BH need 2x2)."""
    if _cfg_f(rec, "config") is None:
        return False
    L = _links(rec)
    for nwpl in (int(_kwv(rec, "num_workers_per_link", 1) or 1), 2, 1):
        if _place(rec, "config", "strided_all_gather_core_grid_offset", L * (nwpl + 1) * 2 + 2, False, (2, 1)):
            if "num_workers_per_link" in rec["kwargs"]:
                rec["kwargs"]["num_workers_per_link"] = {"k": "lit", "v": nwpl}
            return True
    return False


def _fit_agmm(rec):
    """all_gather_matmul_async (1D mcast_in0): AG output width-sharded one shard per ring device (validate
    :76-88), matmul grid = those n cores in row 0 (in0_block_w = shard width; K = n x K_local, weight rescaled);
    output width-sharded on the same row; AG workers num_links x (nwpl + mux) x 2 from the offset in row 1
    (all_gather_async_default_program_factory.cpp:142-223)."""
    pc = _cfg_f(rec, "program_config")
    t = _tensor(rec)
    args = rec.get("args") or []
    if (
        pc is None
        or t is None
        or len(args) < 2
        or not _is_t(args[1])
        or (_raw(rec, "program_config") or {}).get("kind") != "MatmulMultiCoreReuseMultiCast1DProgramConfig"
    ):
        return False
    n = _ring_size(rec)
    if n > _QGRID[0]:
        return False
    Mp = -(-max(1, math.prod(t["shape"][:-1])) // 32) * 32
    Kl = t["shape"][-1]
    if Kl % 32:
        return False
    w = args[1]
    w["shape"][-2] = Kl * n
    Nt = -(-w["shape"][-1] // 32)
    pcn = -(-Nt // n)
    pc.update(in0_block_w=Kl // 32, per_core_M=Mp // 32, per_core_N=pcn)
    if "out_subblock_w" in pc and pcn % int(pc["out_subblock_w"] or 1):
        pc["out_subblock_w"] = 1
    if "out_subblock_h" in pc:
        pc["out_subblock_h"] = 1
    sh = (t.get("mem") or {}).get("shard")
    if isinstance(sh, dict) and sh.get("grid"):
        c = len(_grid_cores(sh["grid"]))
        c = c if c <= n and (Kl // 32) % c == 0 else 1  # input shards inside the matmul row
        sh.update(grid=[[0, 0, c - 1, 0]], shape=[Mp, Kl // c])
    for name, width in (("memory_config_ag", Kl), ("memory_config_mm", pcn * 32)):
        m = (rec.get("kwargs") or {}).get(name)
        if isinstance(m, dict) and m.get("layout") == "WIDTH_SHARDED" and m.get("buffer") == "L1":
            m["shard"] = dict(m.get("shard") or {}, grid=[[0, 0, n - 1, 0]], shape=[Mp, width])
            m["shard"].setdefault("orientation", "ROW_MAJOR")
    nwpl = int(_kwv(rec, "num_workers_per_link", 1) or 1)
    workers = _links(rec) * (nwpl + (0 if nwpl == 1 else 1)) * 2
    return _place(rec, "program_config", "all_gather_core_grid_offset", workers, False, (n, 1))


_FUSED_FIT = {
    "ttnn.transformer.ring_joint_scaled_dot_product_attention": _fit_ring_sdpa,
    "ttnn.transformer.sparse_ring_sdpa": _fit_ring_sdpa,
    "ttnn.experimental.strided_all_gather_minimal_matmul_async": _fit_sagmm,
    "ttnn.experimental.all_gather_matmul_async": _fit_agmm,
}
_shrink_shard_fit = shrink


def shrink(record) -> dict:  # noqa: F811 (extends the shard-grid fitting shrink above)
    out = _shrink_shard_fit(record)
    fn = _FUSED_FIT.get(record.get("op"))
    if fn is None or kernel_key(record)[0] in (UNRESOLVED, "UNKNOWN_OP"):
        return out
    c = copy.deepcopy(out)
    try:
        ok = fn(c)
    except (KeyError, TypeError, ValueError, IndexError):
        ok = False
    if ok and kernel_key(c) == kernel_key(record):
        _note(c, "compute grid + CCL worker offset placed inside 8x4")
        return c
    _note(out, "cannot fit 8x4: compute grid + CCL workers do not fit disjointly")
    return out


# --------------------------------------------------------------------------------------------
# coupled-shape shrink: fused CCL+matmul / ring SDPA / MoE combine kept their per-device model shapes above
# (policy None). Their kernel keys carry no shape, so cut them to a few tiles while keeping every
# validate()-level coupling (cited per op). Applied last; kept only if kernel_key is unchanged.
# --------------------------------------------------------------------------------------------
def _tget(rec, name, pos=None):
    kw = rec.get("kwargs") or {}
    if _is_t(kw.get(name)):
        return kw[name]
    args = rec.get("args") or []
    if pos is not None and pos < len(args) and _is_t(args[pos]):
        return args[pos]
    return None


def _mm_rows(rank, M, W):
    return [1] * (rank - 2) + [M, W]


def _set_row_vec(t, W):
    if t is not None:
        t["shape"] = [1] * (len(t["shape"]) - 1) + [W]


def _cfg_int(rec, cfg_name, field):
    f = _cfg_f(rec, cfg_name) or {}
    v = f.get(field)
    return v if _is_int(v) and v > 0 else None


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _shapes_agmm(rec):
    """all_gather_minimal_matmul_async (device_operation.cpp:225-560): input [..., M, K_l] (M folded, %32),
    weight [n*K_l, N]; fuse_swiglu -> N % 64; chunks -> (N/chunks) % 32; bias [.., N]; ternary a [.., M, N],
    b [.., 1, N] (or [.., M, N]); Ring -> K_l tiles % K_block_size. Recorded blocking is a note (op default
    1-tile blocks) and the grid string resolves to the device grid, so any tile-aligned shape is legal."""
    if (
        _present(rec, "persistent_weight_buffer")
        or _arg(rec, "gather_in1", default=False)
        or _present(rec, "chunk_sizes")
    ):
        return False
    x, w = _tget(rec, "input_tensor", 0), _tget(rec, "weight_tensor", 1)
    if x is None or w is None:
        return False
    n = _ring_size(rec)
    kb = _cfg_int(rec, "config", "K_block_size") or 2
    Kl, M = 32 * kb, 64
    chunks = _arg(rec, "chunks", default=1) or 1
    N = 128 if _arg(rec, "fuse_swiglu", default=False) else 64 * max(1, int(chunks))
    x["shape"] = _mm_rows(len(x["shape"]), M, Kl)
    w["shape"] = [1] * (len(w["shape"]) - 2) + [n * Kl, N]
    _set_row_vec(_tget(rec, "bias_tensor"), N)
    a = _tget(rec, "addcmul_input_tensor1") or _tget(rec, "fused_ternary_input_a")
    b = _tget(rec, "addcmul_input_tensor2") or _tget(rec, "fused_ternary_input_b")
    if a is not None:
        a["shape"] = _mm_rows(len(a["shape"]), M, N)
    if b is not None:
        b["shape"] = _mm_rows(len(b["shape"]), 1 if b["shape"][-2] == 1 else M, N)
    pob = _tget(rec, "persistent_output_buffer")
    if pob is not None:
        pob["shape"] = _mm_rows(len(pob["shape"]), M, n * Kl)
    nout = N // 2 if _arg(rec, "fuse_swiglu", default=False) else N
    for o in rec.get("outs") or []:
        if _is_t(o):
            o["shape"] = _mm_rows(len(o["shape"]), M, nout // max(1, int(chunks)))  # one matmul output per chunk
    return "M=%d K_local=%d N=%d" % (M, Kl, N)


def _shapes_sagmm(rec):
    """strided_all_gather_minimal_matmul_async (op.cpp:18-90): input [1,1,M,K_l], weight [n*K_l, N]; strided AG
    walks K in K_block_size chunks -> K_l = K_block tiles; N = 2 N_block per core on the [gx,1] grid;
    ternary a [.., M, N], b [.., 1|M, N]; bias [.., N]; swiglu -> N/chunks % 64."""
    x, w = _tget(rec, "input_tensor", 0), _tget(rec, "weight_tensor", 1)
    if x is None or w is None:
        return False
    n = _ring_size(rec)
    kb = _cfg_int(rec, "config", "K_block_size") or 2
    nb = _cfg_int(rec, "config", "N_block_size") or 2
    gx = ((_cfg_f(rec, "config") or {}).get("compute_with_storage_grid_size") or [1, 1])[0]
    gx = gx if _is_int(gx) else 1
    chunks = max(1, int(_arg(rec, "chunks", default=1) or 1))
    Kl, M = 32 * kb, 64
    N = 32 * nb * gx
    unit = 64 * chunks if _arg(rec, "fuse_swiglu", default=False) else 32 * chunks
    N = -(-N // unit) * unit
    x["shape"] = _mm_rows(len(x["shape"]), M, Kl)
    w["shape"] = [1] * (len(w["shape"]) - 2) + [n * Kl, N]
    _set_row_vec(_tget(rec, "bias"), N)
    a, b = _tget(rec, "fused_ternary_input_a"), _tget(rec, "fused_ternary_input_b")
    if a is not None:
        a["shape"] = _mm_rows(len(a["shape"]), M, N)
    if b is not None:
        b["shape"] = _mm_rows(len(b["shape"]), 1 if b["shape"][-2] == 1 else M, N)
    pob = _tget(rec, "persistent_output_buffer")
    if pob is not None:
        pob["shape"] = _mm_rows(len(pob["shape"]), M, n * Kl)
    outs = [o for o in rec.get("outs") or [] if _is_t(o)]
    for i, o in enumerate(outs):
        o["shape"] = _mm_rows(len(o["shape"]), M, n * Kl if i == 0 else N // chunks)
    return "M=%d K_local=%d N=%d" % (M, Kl, N)


def _shapes_mmsrs(rec):
    """minimal_matmul_strided_reduce_scatter_async (op.cpp:130-397): input [1,1,M,K], weight [K,N],
    N_tiles % ring_size == 0, addcmul a [.., M, N/n], b [.., 1|M, N/n]; RS needs mm N_block_wt <= slice_Wt
    (program.cpp:236-238). With an explicit config N (and its blocking) is kept and only M/K shrink
    (M = M_block rows per grid row, K = K_block tiles); without one the default 8-tile blocks on the
    device grid need slice_Wt >= 8 -> N = n * 256."""
    x, w = _tget(rec, "input_tensor", 0), _tget(rec, "weight_tensor", 1)
    if x is None or w is None:
        return False
    n = _ring_size(rec)
    cfg = _cfg_f(rec, "config")
    if cfg is not None and _cfg_int(rec, "config", "M_block_size") and _cfg_int(rec, "config", "K_block_size"):
        g = cfg.get("compute_with_storage_grid_size")
        gy = g[1] if isinstance(g, list) and _is_int(g[1]) else 1
        if isinstance(g, list) and _is_int(g[0]) and gy > 2:
            gy = 2  # 2 matmul rows; the RS workers go in the row just below (offset fixed up below)
            cfg["compute_with_storage_grid_size"] = [g[0], gy]
            for pos in range(len(rec.get("args") or [])):
                v = rec["args"][pos]
                if (
                    isinstance(v, dict)
                    and v.get("k") == "lit"
                    and isinstance(v.get("v"), str)
                    and v["v"].startswith("CoreCoord(")
                ):
                    v["v"] = "CoreCoord(0, %d)" % gy
            off = (rec.get("kwargs") or {}).get("reduce_scatter_core_grid_offset")
            if isinstance(off, dict) and off.get("k") == "lit":
                off["v"] = [0, gy] if isinstance(off.get("v"), list) else "CoreCoord(0, %d)" % gy
        M = 32 * cfg["M_block_size"] * gy
        K = 32 * cfg["K_block_size"]
        N = w["shape"][-1]
    else:
        M, K, N = 64, 64, n * 256
    x["shape"] = _mm_rows(len(x["shape"]), M, K)
    w["shape"] = [1] * (len(w["shape"]) - 2) + [K, N]
    _set_row_vec(_tget(rec, "bias"), N)
    a, b = _tget(rec, "addcmul_input_tensor1"), _tget(rec, "addcmul_input_tensor2")
    if a is not None:
        a["shape"] = _mm_rows(len(a["shape"]), M, N // n)
    if b is not None:
        b["shape"] = _mm_rows(len(b["shape"]), 1 if b["shape"][-2] == 1 else M, N // n)
    outs = [o for o in rec.get("outs") or [] if _is_t(o)]
    for i, o in enumerate(outs):
        o["shape"] = _mm_rows(len(o["shape"]), M, N if i == 0 else N // n)
    return "M=%d K=%d N=%d" % (M, K, N)


def _shapes_ring_joint(rec):
    """ring_joint_sdpa (device_operation.cpp:657-980): q/k/v [B, H, N_l, D], joint [B, H, L, D] ('rear'),
    logical_n = n*N_l (<= capacity), q/k chunks tile multiples; keep N_l a multiple of both chunks and L a
    multiple of the q chunk so the chunk loops stay whole. Heads -> 2 (head loop count only)."""
    if (
        _present(rec, "sliding_window_size")
        or _arg(rec, "is_balanced", default=False)
        or _present(rec, "dynamic_local_n")
        or _arg(rec, "is_cross", default=False)
        or _arg(rec, "logical_l", default=0)
    ):
        return False
    args = rec.get("args") or []
    if len(args) < 3 or not all(_is_t(a) for a in args[:3]):
        return False
    q = args[0]
    if q["shape"][2] != args[1]["shape"][2]:
        return False  # chunked prefill (N_q < N_kv): keep
    pc = _cfg_f(rec, "program_config") or {}
    qc, kc = pc.get("q_chunk_size"), pc.get("k_chunk_size")
    if not (_is_int(qc) and _is_int(kc)):
        return False
    n = _ring_size(rec)
    H = min(2, q["shape"][1])
    if any(a["shape"][1] != q["shape"][1] for a in args[1:3]):
        return False  # GQA: keep head ratio
    Nl = math.lcm(qc, kc)
    if Nl > q["shape"][2]:
        return False
    D = q["shape"][3]
    for a in args[:3]:
        a["shape"] = [a["shape"][0], H, Nl, a["shape"][3]]
    L = None
    for a in args[3:6]:
        if _is_t(a):
            L = min(a["shape"][2], qc)
            a["shape"] = [a["shape"][0], H, L, a["shape"][3]]
    kw = rec.get("kwargs") or {}
    if isinstance(_kwv(rec, "logical_n"), int):
        kw["logical_n"] = {"k": "lit", "v": n * Nl}
    for name in ("persistent_output_buffer_k", "persistent_output_buffer_v"):
        if _is_t(kw.get(name)):
            kw[name]["shape"] = [kw[name]["shape"][0], H, n * Nl, kw[name]["shape"][3]]
    outs = rec.get("outs") or []
    for i, o in enumerate(outs):
        if _is_t(o):
            o["shape"] = [o["shape"][0], H, (L if i == 1 and L else Nl), o["shape"][3]]
    return "H=%d N_local=%d L=%s D=%d" % (H, Nl, L, D)


def _shapes_a2a_combine(rec):
    """all_to_all_combine (device_operation.cpp:20-107): only experts/devices/batch/seq are validated; the
    hidden dim is the row-major page width -> 256 (512 B pages)."""
    x = _tget(rec, "input_tensor", 0)
    if x is None or x.get("layout") != "ROW_MAJOR":
        return False
    H = 256
    if x["shape"][-1] <= H:
        return False
    x["shape"][-1] = H
    for o in rec.get("outs") or []:
        if _is_t(o):
            o["shape"][-1] = H
    ot = _tget(rec, "output_tensor")
    if ot is not None:
        ot["shape"][-1] = H
    return "hidden -> %d" % H


def _shapes_high_bw(rec):
    """high_bw_all_gather with an ND-sharded input (quasar/high_bw_all_gather/device/device_operation.cpp:325-397):
    output == input padded with dim * n (batch 1 when input_batch_index is set), input_batch_index < input batch,
    gathered_dim_size in (0, out[dim]] and % n == 0. The generic cut shrinks the input below its ND shard and leaves
    output / gathered_dim_size at the original sizes; rebuild them together. Input width = shard width, 2 shard
    rows, batch = input_batch_index + 1; gathered_dim_size stays 'full' when it was the whole output, else n tiles."""
    x = _tget(rec, "input_tensor", 0)
    if x is None or (_mem(x) or {}).get("layout") != "ND_SHARDED":
        return False
    sh = ((_mem(x) or {}).get("shard") or {}).get("shape")
    dim = int(_arg(rec, "dim", 1, default=2))
    if not isinstance(sh, list) or len(sh) != len(x["shape"]) or dim != len(x["shape"]) - 2:
        return False
    n = _ring_size(rec)
    kw = rec.get("kwargs") or {}
    idx = _arg(rec, "input_batch_index")
    gds = _arg(rec, "gathered_dim_size")
    out = _tget(rec, "output_tensor")
    full = out is not None and gds is not None and gds == out["shape"][dim]
    rows = 2 * sh[-2]
    batch = (int(idx) + 1) if idx is not None else 1
    x["shape"] = [batch] + [1] * (len(sh) - 3) + [rows, sh[-1]]
    o_shape = [1 if idx is not None else batch] + [1] * (len(sh) - 3) + [rows * n, sh[-1]]
    for o in ([out] if out is not None else []) + list(rec.get("outs") or []):
        if _is_t(o):
            o["shape"] = list(o_shape)
    if gds is not None:
        kw["gathered_dim_size"] = {"k": "lit", "v": rows * n if full else n * 32}
    return "nd-sharded input [%s] -> out %s, gathered_dim_size %s" % (
        ",".join(map(str, x["shape"])),
        o_shape,
        (kw.get("gathered_dim_size") or {}).get("v"),
    )


_COUPLED_SHAPES = {
    "ttnn.experimental.high_bw_all_gather": _shapes_high_bw,
    "ttnn.experimental.quasar.high_bw_all_gather": _shapes_high_bw,
    "ttnn.experimental.all_gather_minimal_matmul_async": _shapes_agmm,
    "ttnn.experimental.strided_all_gather_minimal_matmul_async": _shapes_sagmm,
    "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async": _shapes_mmsrs,
    "ttnn.transformer.ring_joint_scaled_dot_product_attention": _shapes_ring_joint,
    "ttnn.all_to_all_combine": _shapes_a2a_combine,
}
_shrink_fused_fit = shrink


def _fill_output_shard(rec):
    """A sharded output memory_config recorded without its shard spec (the model builds it from the runtime shape)
    TT_FATALs in TensorLayout ("MemoryConfig must have Shard Spec", tensor_layout.cpp:124-126) when the op computes
    its output spec from it. Take the shard of the recorded (shrunk) output, when that output has the same layout."""
    mc = (rec.get("kwargs") or {}).get("memory_config")
    if not (isinstance(mc, dict) and mc.get("k") == "mem") or mc.get("shard") is not None:
        return False
    lay = mc.get("layout") or ""
    if not lay.endswith("_SHARDED") or lay == "ND_SHARDED":
        return False
    outs = [o for o in rec.get("outs") or [] if _is_t(o)]
    m = _mem(outs[0]) if outs else None
    if not m or m.get("layout") != lay or not isinstance(m.get("shard"), dict):
        return False
    mc["shard"] = copy.deepcopy(m["shard"])
    _note(rec, "memory_config shard spec taken from the recorded output (%s)" % m["shard"].get("shape"))
    return True


def _shrink_coupled(record):
    out = _shrink_fused_fit(record)
    fn = _COUPLED_SHAPES.get(record.get("op"))
    if fn is None or kernel_key(record)[0] in (UNRESOLVED, "UNKNOWN_OP"):
        return out
    c = copy.deepcopy(out)
    try:
        msg = fn(c)
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
        msg = False
    if msg and kernel_key(c) == kernel_key(record):
        _note(c, "coupled per-device shapes cut (%s)" % msg)
        return c
    return out


def shrink(record) -> dict:  # noqa: F811 (extends the fused-op grid fitting shrink above)
    out = _shrink_coupled(record)
    if kernel_key(record)[0] not in (UNRESOLVED, "UNKNOWN_OP"):
        c = copy.deepcopy(out)
        if _fill_output_shard(c) and kernel_key(c) == kernel_key(record):
            return c
    return out


# --------------------------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------------------------
def _t(shape, dtype="BFLOAT16", layout="TILE", mem=None):
    return {
        "k": "t",
        "shape": shape,
        "dtype": dtype,
        "layout": layout,
        "mem": mem or {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
    }


def _L(v):
    return {"k": "lit", "v": v}


def _rec(op, args, kwargs, mesh, skus, ccl, outs=None):
    return {
        "op": op,
        "source": "selfcheck",
        "mesh": {"shape": mesh, "skus": skus},
        "multi_device": True,
        "ccl": ccl,
        "args": args,
        "kwargs": kwargs,
        "outs": outs or [],
        "confidence": "resolved",
        "notes": "",
    }


def _examples():
    G = ["wh_galaxy"]
    T3K = ["wh_llmbox"]
    QB = ["bh_quietbox_2"]
    ws = lambda cores, shard: {
        "layout": "WIDTH_SHARDED",
        "buffer": "L1",
        "shard": {"grid": [[0, 0, cores - 1, 0]], "shape": shard, "orientation": "ROW_MAJOR"},
    }
    ex = []
    # llama-70b galaxy: all_reduce on axis 0 (8) and axis 1 (4), decode-sized
    ex.append(
        _rec(
            "ttnn.all_reduce",
            [_t([1, 1, 32, 2048], "BFLOAT8_B")],
            {"cluster_axis": _L(0)},
            [8, 4],
            G,
            {"cluster_axis": 0, "topology": "Ring", "num_links": 1, "ring_size": 8},
        )
    )
    ex.append(
        _rec(
            "ttnn.all_reduce",
            [_t([1, 1, 32, 1280])],
            {"cluster_axis": _L(1)},
            [8, 4],
            G,
            {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "ring_size": 4},
        )
    )
    # prefill all_reduce (big -> ring RS, unicast AG on WH)
    ex.append(
        _rec(
            "ttnn.all_reduce",
            [_t([1, 1, 2048, 8192], "BFLOAT8_B")],
            {"cluster_axis": _L(1)},
            [8, 4],
            G,
            {"cluster_axis": 1, "topology": "Ring", "num_links": 4, "ring_size": 4},
        )
    )
    # galaxy reduce_scatter (prefill, big) on axis 1 and small decode on axis 0 (direct path)
    ex.append(
        _rec(
            "ttnn.reduce_scatter",
            [_t([1, 1, 2048, 3584], "BFLOAT8_B")],
            {"dim": _L(3), "cluster_axis": _L(1), "num_links": _L(4)},
            [8, 4],
            G,
            {"cluster_axis": 1, "topology": "Ring", "num_links": 4, "dim": 3, "ring_size": 4},
        )
    )
    ex.append(
        _rec(
            "ttnn.reduce_scatter",
            [_t([1, 1, 32, 3584])],
            {"dim": _L(3), "cluster_axis": _L(0)},
            [8, 4],
            G,
            {"cluster_axis": 0, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 8},
        )
    )
    # galaxy all_gather axis 0 / axis 1
    ex.append(
        _rec(
            "ttnn.all_gather",
            [_t([1, 1, 32, 1280])],
            {"dim": _L(3), "cluster_axis": _L(1)},
            [8, 4],
            G,
            {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4},
        )
    )
    ex.append(
        _rec(
            "ttnn.all_gather",
            [_t([1, 1, 4096, 1024], "BFLOAT8_B")],
            {"dim": _L(3), "cluster_axis": _L(0)},
            [8, 4],
            G,
            {"cluster_axis": 0, "topology": "Ring", "num_links": 4, "dim": 3, "ring_size": 8},
        )
    )
    # T3K 1x8 ring all_gather (async, persistent)
    ex.append(
        _rec(
            "ttnn.experimental.all_gather_async",
            [_t([1, 1, 128, 1024], "BFLOAT8_B")],
            {
                "dim": _L(3),
                "multi_device_global_semaphore": {"k": "expr", "v": "sems"},
                "num_links": _L(1),
                "topology": _L("ttnn.Topology.Ring"),
                "persistent_output_buffer": _t([1, 1, 128, 8192], "BFLOAT8_B"),
            },
            [1, 8],
            T3K,
            {"topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 8},
        )
    )
    # llama sharded AG (exact-shape version) on galaxy axis 1
    ex.append(
        _rec(
            "ttnn.experimental.all_gather_async",
            [_t([1, 1, 32, 32], mem=ws(1, [32, 32]))],
            {
                "dim": _L(3),
                "cluster_axis": _L(1),
                "memory_config": {"k": "mem", **ws(1, [32, 128])},
                "topology": _L("Linear"),
            },
            [8, 4],
            G,
            {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 4},
        )
    )
    # QB2 1x4 Linear
    ex.append(
        _rec(
            "ttnn.experimental.reduce_scatter_minimal_async",
            [_t([1, 1, 1024, 4096])],
            {"dim": _L(3), "topology": _L("Linear"), "num_links": _L(2), "cluster_axis": _L(1)},
            [1, 4],
            QB,
            {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 4},
        )
    )
    ex.append(
        _rec(
            "ttnn.all_gather",
            [_t([1, 1, 32, 512])],
            {"dim": _L(3), "cluster_axis": _L(1)},
            [1, 4],
            QB,
            {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 4, "fabric": "1D"},
        )
    )
    # T3K 2x4: Ring requested on a 4-axis that does not wrap -> Linear
    ex.append(
        _rec(
            "ttnn.experimental.reduce_scatter_minimal_async",
            [_t([1, 1, 32, 2048], mem=ws(8, [32, 256]))],
            {
                "dim": _L(3),
                "topology": _L("Ring"),
                "cluster_axis": _L(1),
                "memory_config": {"k": "mem", **ws(8, [32, 64])},
            },
            [2, 4],
            T3K,
            {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4},
        )
    )
    # llama TG all_reduce_async device op
    ex.append(
        _rec(
            "ttnn.experimental.all_reduce_async",
            [_t([1, 1, 32, 1280], mem=ws(40, [32, 32])), _t([1, 1, 32, 5120], mem=ws(40, [32, 128]))],
            {
                "cluster_axis": _L(0),
                "multi_device_global_semaphore": {"k": "expr", "v": "sem"},
                "num_links": _L(3),
                "topology": _L("Linear"),
                "use_noc1_only": _L(False),
            },
            [8, 4],
            G,
            {"cluster_axis": 0, "topology": "Linear", "num_links": 3, "ring_size": 8},
        )
    )
    # DiT 2x4 ring joint attention (SP on axis 1 of a ring-wired system)
    ex.append(
        _rec(
            "ttnn.transformer.ring_joint_scaled_dot_product_attention",
            [
                _t([1, 10, 1024, 128]),
                _t([1, 10, 1024, 128]),
                _t([1, 10, 1024, 128]),
                _t([1, 10, 128, 128]),
                _t([1, 10, 128, 128]),
                _t([1, 10, 128, 128]),
            ],
            {
                "persistent_output_buffer_k": _t([1, 10, 4096, 128]),
                "persistent_output_buffer_v": _t([1, 10, 4096, 128]),
                "joint_strategy": _L("rear"),
                "logical_n": _L(4096),
                "cluster_axis": _L(1),
                "num_links": _L(1),
                "topology": _L("Ring"),
                "is_causal": _L(False),
            },
            [2, 4],
            ["bh_galaxy"],
            {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "ring_size": 4, "dim": 2},
        )
    )
    ex.append(
        _rec(
            "ttnn.transformer.ring_joint_scaled_dot_product_attention",
            [_t([1, 10, 1024, 128]), _t([1, 10, 1024, 128]), _t([1, 10, 1024, 128])],
            {
                "persistent_output_buffer_k": _t([1, 10, 2048, 128]),
                "persistent_output_buffer_v": _t([1, 10, 2048, 128]),
                "logical_n": _L(2048),
                "cluster_axis": _L(0),
                "num_links": _L(1),
                "topology": _L("Linear"),
            },
            [2, 4],
            T3K,
            {"cluster_axis": 0, "topology": "Linear", "num_links": 1, "ring_size": 2, "dim": 2},
        )
    )
    # MoE all_to_all dispatch/combine (galaxy, axis 0)
    ex.append(
        _rec(
            "ttnn.all_to_all_dispatch",
            [
                _t([32, 1, 1, 7168], layout="ROW_MAJOR"),
                _t([32, 1, 1, 8], "UINT16", "ROW_MAJOR"),
                _t([1, 1, 256, 32], "UINT16", "ROW_MAJOR"),
            ],
            {"cluster_axis": _L(0), "num_links": _L(4), "topology": _L("Linear")},
            [8, 4],
            G,
            {"cluster_axis": 0, "topology": "Linear", "num_links": 4, "ring_size": 8},
        )
    )
    ex.append(
        _rec(
            "ttnn.all_to_all_combine",
            [
                _t([8, 256, 1, 7168], layout="ROW_MAJOR"),
                _t([1, 256, 1, 8], "UINT16", "ROW_MAJOR"),
                _t([1, 1, 256, 32], "UINT16", "ROW_MAJOR"),
            ],
            {"cluster_axis": _L(0), "num_links": _L(4), "topology": _L("Ring"), "local_reduce": _L(False)},
            [8, 4],
            G,
            {"cluster_axis": 0, "topology": "Ring", "num_links": 4, "ring_size": 8},
        )
    )
    ex.append(
        _rec(
            "ttnn.experimental.all_to_all_dispatch_metadata",
            [_t([1, 1, 32, 7168], layout="ROW_MAJOR")],
            {"cluster_axis": _L(0), "num_links": _L(2), "dispatch_algorithm": _L("SPARSE_MCAST_SHORTEST_PATH")},
            [8, 4],
            ["bh_galaxy"],
            {"cluster_axis": 0, "num_links": 2, "ring_size": 8},
        )
    )
    # deepseek RS (cannot shrink)
    ex.append(
        _rec(
            "ttnn.experimental.deepseek_moe_reduce_scatter",
            [
                {
                    "k": "tlist",
                    "v": [_t([1, 1, 32, 7168], mem={"layout": "ND_SHARDED", "buffer": "L1", "shard": None})] * 8,
                }
            ],
            {"dim": _L(-1), "cluster_axis": _L(0), "num_links": _L(4), "topology": _L("Ring")},
            [8, 4],
            ["bh_galaxy"],
            {"cluster_axis": 0, "topology": "Ring", "num_links": 4, "ring_size": 8},
        )
    )
    # AGMM / MMRS prefill
    ex.append(
        _rec(
            "ttnn.experimental.all_gather_minimal_matmul_async",
            [_t([1, 1, 4096, 640]), _t([1, 1, 2560, 1280])],
            {
                "persistent_output_buffer": _t([1, 1, 4096, 2560]),
                "cluster_axis": _L(1),
                "topology": _L("Ring"),
                "num_links": _L(2),
                "bias_tensor": _t([1, 1, 32, 1280]),
            },
            [2, 4],
            ["bh_galaxy"],
            {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "ring_size": 4, "dim": 3},
        )
    )
    ex.append(
        _rec(
            "ttnn.experimental.matmul_reduce_scatter_prefill",
            [_t([1, 1, 4096, 1024], "BFLOAT8_B"), _t([1024, 7168], "BFLOAT4_B")],
            {"cluster_axis": _L(1), "scatter_dim": _L(-1), "topology": _L("Ring")},
            [8, 4],
            ["bh_galaxy"],
            {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "ring_size": 4},
        )
    )
    ex.append(
        _rec(
            "ttnn.experimental.llama_rs_matmul",
            [_t([1, 1, 32, 2048]), _t([1, 1, 2048, 3584])],
            {"cluster_axis": _L(1), "num_links": _L(3), "topology": _L("Linear"), "rs_tensor": _t([1, 1, 32, 3584])},
            [8, 4],
            G,
            {"cluster_axis": 1, "topology": "Linear", "num_links": 3, "ring_size": 4},
        )
    )
    ex.append(
        _rec(
            "ttnn.point_to_point",
            [_t([1, 1, 32, 7168]), _L([0, 0]), _L([0, 1])],
            {"topology": _L("Linear")},
            [1, 8],
            T3K,
            {"topology": "Linear", "ring_size": 8},
        )
    )
    ex.append(
        _rec(
            "ttnn.mesh_partition",
            [_t([1, 1, 2752, 2560]), _L(3)],
            {"cluster_axis": _L(1)},
            [1, 4],
            QB,
            {"cluster_axis": 1, "ring_size": 4},
        )
    )
    ex.append(
        _rec(
            "ttnn.experimental.neighbor_pad_async",
            [_t([1, 8, 64, 64, 128], layout="ROW_MAJOR")],
            {
                "dim": _L([2]),
                "padding_left": _L([1]),
                "padding_right": _L([1]),
                "cluster_axis": _L([1]),
                "num_links": _L([1]),
                "padding_mode": _L("zeros"),
            },
            [2, 4],
            ["bh_galaxy"],
            {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "ring_size": 4},
        )
    )
    # --- from extract/ (gpt_oss.json, llama3_70b_galaxy.json, ttt_compat_common.json), trimmed ---
    DR = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
    ex.append(
        _rec(
            "ttnn.experimental.reduce_scatter_minimal_direct",
            [_t([32, 1, 128, 2880], "BFLOAT8_B"), _L(2)],
            {"cluster_axis": _L(1), "num_links": _L(2), "memory_config": {"k": "mem", **DR}},
            [1, 4],
            QB,
            {"cluster_axis": 1, "topology": None, "num_links": 2, "dim": 2, "ring_size": 4},
            outs=[_t([32, 1, 32, 2880], "BFLOAT8_B")],
        )
    )
    ex.append(
        _rec(
            "ttnn.experimental.all_gather_async_reversed",
            [_t([1, 1, 512, 1024], "BFLOAT8_B")],
            {
                "dim": _L(2),
                "cluster_axis": _L(1),
                "topology": _L("Ring"),
                "num_links": _L(4),
                "memory_config": {"k": "mem", **DR},
            },
            [8, 4],
            ["wh_galaxy_perf"],
            {"cluster_axis": 1, "topology": "Ring", "num_links": 4, "dim": 2, "ring_size": 4},
            outs=[_t([1, 1, 2048, 1024], "BFLOAT8_B")],
        )
    )
    ex.append(
        _rec(
            "ttnn.experimental.all_gather_matmul_async",
            [_t([1, 1, 1, 512], mem=ws(4, [32, 128])), _t([4096, 512], "BFLOAT8_B")],
            {
                "dim": _L(3),
                "all_gather_core_grid_offset": _L([0, 4]),
                "num_links": _L(4),
                "topology": _L("Ring"),
                "chunks_per_sync": _L(1),
                "num_workers_per_link": _L(1),
                "program_config": {
                    "k": "cfg",
                    "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                    "fields": {"mcast_in0": True},
                },
            },
            [1, 8],
            ["wh_galaxy_perf"],
            {"cluster_axis": None, "topology": "Ring", "num_links": 4, "dim": 3, "ring_size": 8},
        )
    )
    ex.append(
        _rec(
            "ttnn.experimental.llama_rs_create_heads",
            [],
            {
                "input_tensor": _t([1, 1, 32, 1280], mem=ws(20, [32, 64])),
                "intermediate_packet_buffer": _t([1, 1, 32, 2560], layout="ROW_MAJOR", mem=ws(5, [32, 512])),
                "dim": _L(3),
                "cluster_axis": _L(1),
                "topology": _L("Ring"),
                "num_links": _L(4),
                "num_heads": _L(8),
                "num_kv_heads": _L(1),
            },
            [8, 4],
            ["wh_galaxy_perf"],
            {"cluster_axis": 1, "topology": "Ring", "num_links": 4, "dim": 3, "ring_size": 4},
        )
    )
    ex.append(
        _rec(
            "ttnn.experimental.all_gather_concat",
            [
                _t(
                    [1, 8, 8, 128],
                    mem={
                        "layout": "HEIGHT_SHARDED",
                        "buffer": "L1",
                        "shard": {"grid": [[1, 0, 3, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                    },
                ),
                _t([1, 32, 32, 128], layout="ROW_MAJOR"),
                _L(1),
            ],
            {"cluster_axis": _L(1), "topology": _L("Ring"), "num_links": _L(4), "num_heads": _L(8)},
            [8, 4],
            ["wh_galaxy_perf"],
            {"cluster_axis": 1, "topology": "Ring", "num_links": 4, "dim": 1, "ring_size": 4},
        )
    )
    # unresolved
    ex.append(
        _rec(
            "ttnn.all_gather",
            [{"k": "t", "shape": [1, 1, {"k": "expr", "v": "seq"}, 1024], "dtype": "BFLOAT16", "layout": "TILE"}],
            {"dim": _L(3)},
            [1, 8],
            T3K,
            {"topology": "Ring", "ring_size": 8},
        )
    )
    return ex


if __name__ == "__main__":
    for rec in _examples():
        k0 = kernel_key(rec)
        s = shrink(rec)
        k1 = kernel_key(s)
        ok = k0 == k1 or (k0[0] == UNRESOLVED and s["mesh"] == rec["mesh"]) or s.get("key_changed_by_dtype")
        print(
            "%-62s %-8s -> %-8s %s" % (rec["op"], rec["mesh"]["shape"], s["mesh"]["shape"], "OK" if ok else "MISMATCH")
        )
        print("    key:", k0[:4])
        print(
            "    shapes:",
            [t["shape"] for t in _all_tensor_dicts(rec)][:3],
            "->",
            [t["shape"] for t in _all_tensor_dicts(s)][:3],
        )
        print("    ", s.get("notes"))
        assert ok, (k0, k1)
        assert kernel_key(shrink(s)) == k1 or k0[0] == UNRESOLVED
        dts = {t.get("dtype") for t in _all_tensor_dicts(s)}
        if k0[0] != UNRESOLVED:
            assert not (dts & set(_BFP)), (rec["op"], dts)
        if rec["op"] in _MX_REJECT:
            assert "MXFP8_E4M3" not in dts, rec["op"]
        for t in _all_tensor_dicts(s):
            assert not (t.get("dtype", "").startswith("MX") and t.get("layout") != "TILE"), "MX must be TILE"
    # dtype-forced key change (not reachable with the real policies: size gates are monotone and the shape search
    # compensates).  Pretend reduce_scatter rejected MX and had pinned shapes: a 476 KB bfp8 input takes the direct
    # path (<= 512 KB, reduce_scatter.cpp:52) but ~896 KB as BFLOAT16 falls back to the ring factory.
    _MX_REJECT.add("ttnn.reduce_scatter")
    _saved = _POLICY["ttnn.reduce_scatter"]
    _POLICY["ttnn.reduce_scatter"] = ("fixed", None, False)
    try:
        rec = _rec(
            "ttnn.reduce_scatter",
            [_t([1, 1, 64, 7168], "BFLOAT8_B")],
            {"dim": _L(3), "cluster_axis": _L(1)},
            [1, 4],
            ["bh_quietbox_2"],
            {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4},
        )
        assert kernel_key(rec)[0] == "ReduceScatterMinimalDirect", kernel_key(rec)
        s = shrink(rec)
        assert s.get("key_changed_by_dtype") is True and kernel_key(s)[0] == "ReduceScatterProgram/Ring", (
            s.get("notes"),
            kernel_key(s),
        )
        assert {t["dtype"] for t in _all_tensor_dicts(s)} == {"BFLOAT16"}
        print("dtype-forced key change flagged:", s["notes"])
    finally:
        _MX_REJECT.discard("ttnn.reduce_scatter")
        _POLICY["ttnn.reduce_scatter"] = _saved
    # every extracted CCL record must key + shrink without raising, keep its key (or flag a dtype change),
    # and drop block-float dtypes
    import glob as _glob
    import json as _json
    import os as _os

    _n = _bad = 0
    for _f in sorted(
        _glob.glob(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "extract", "*.json"))
    ):
        for rec in _json.load(open(_f)).get("records", []):
            if rec.get("op") not in _KEYS:
                continue
            _n += 1
            k0 = kernel_key(rec)
            s = shrink(rec)
            k1 = kernel_key(s)
            ok = k0 == k1 or s.get("key_changed_by_dtype") or k0[0] == UNRESOLVED
            ok = ok and not ({t.get("dtype") for t in _all_tensor_dicts(s)} & set(_BFP))
            if not ok:
                _bad += 1
                print("EXTRACT MISMATCH", _f, rec["op"], k0, k1)
    print("extracted CCL records checked: %d, failures: %d" % (_n, _bad))
    assert _bad == 0
    print("all self-checks passed")
