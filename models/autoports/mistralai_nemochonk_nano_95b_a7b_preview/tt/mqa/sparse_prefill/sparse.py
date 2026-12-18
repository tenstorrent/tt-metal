"""Sparse MQA prefill programs (README.md): indexer passes (kernels/idx_pass.cpp), attention over the union records
(kernels/attn_unit.cpp) and the cross-chip combine (ttnn ops).

Every chip works on ALL query rows of the chunk against its OWN keys (the caches are sharded by sequence, cache.py):
no K/V/indexer-key exchange; only the per-query histograms (4 small all-gathers) and the softmax statistics move.
"""
from __future__ import annotations

import os

import torch

import ttnn

from ...fused.program import FusedProgram, Role, Variant

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TOPK = 2048
UQ = 16  # queries per attention unit
CAP = UQ * TOPK  # union records per unit (each query selects <= 2048 keys of a chip)
CAPQ = 6144  # v2: candidates per query row and chip
SAMP = 16  # v2: sampled key tiles (1 in SAMP) for the candidate threshold
NEG = -1.0e30
PROF = {}  # NEMOCHONK_SP_PROF=1: seconds per stage (synchronized), accumulated

_CONST = {}


def _rep_const(mesh, key, tiles):
    if key not in _CONST:
        t = torch.cat(tiles, 0).reshape(1, 1, -1, 32)
        _CONST[key] = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return _CONST[key]


def idx_consts(mesh):
    """I, MASK (-1e30 above the diagonal), P_0..P_15 (bit packing: P_t[k, 2t + (k >= 16)] = 2^(k % 16))."""
    eye = torch.eye(32)
    mask = torch.triu(torch.full((32, 32), NEG), 1)
    ps = []
    for t in range(16):
        p = torch.zeros(32, 32)
        for k in range(32):
            p[k, 2 * t + (k >= 16)] = float(2 ** (k % 16))
        ps.append(p)
    return _rep_const(mesh, ("idx", id(mesh)), [eye, mask] + ps)


def attn_consts(mesh):
    """E_0..E_7 (row r of row tile rt is query 2 rt + r // 16 of the unit), ONES."""
    es = []
    for rt in range(8):
        e = torch.zeros(32, 32)
        for r in range(32):
            e[r, 2 * rt + r // 16] = 1.0
        es.append(e)
    return _rep_const(mesh, ("attn", id(mesh)), es + [torch.ones(32, 32)])


def _grid(mesh):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def _lpt(costs, ncores):
    """Longest-processing-time assignment: list of item lists per core."""
    order = sorted(range(len(costs)), key=lambda i: -costs[i])
    loads = [0.0] * ncores
    out = [[] for _ in range(ncores)]
    for i in order:
        k = min(range(ncores), key=lambda c: loads[c])
        out[k].append(i)
        loads[k] += costs[i]
    for o in out:
        o.sort()
    return out


def _alloc(mesh, shape, dtype, layout):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)


def _listw(lists) -> int:
    """Per-core runtime-arg list width. Passed as the named compile-time arg LISTW so it is part of the program
    hash: tt-metal rejects a cached program whose per-core runtime-arg count changes (#61385)."""
    return max(1, max(len(x) for x in lists))


def _per_core_lists(lists, cores):
    width = _listw(lists)
    table = {(c.x, c.y): [len(lst)] + lst + [0] * (width - len(lst)) for c, lst in zip(cores, lists)}
    return lambda chip, c: table[(c.x, c.y)]  # noqa: E731


class Indexer:
    """The 5 passes of one chunk. Inputs: qI [1,1,Tp,512] bf16 TILE, wI [1,1,Tp,32] bf16 TILE (cols 0..3)."""

    def __init__(self, mesh, cache, pt, p0: int, a: int, n_valid: int, Tp: int):
        self.mesh, self.cache, self.pt = mesh, cache, pt
        self.nd = mesh.shape[1]
        self.p0, self.a, self.nv, self.Tp = p0, a, n_valid, Tp
        self.nqt = Tp // 32
        self.cores = _grid(mesh)
        B = 32 * self.nd
        costs = [(p0 + 32 * qt) / B + 2 for qt in range(self.nqt)]
        from . import stable

        if stable.enabled():
            # shape-stable programs: every core, ceil(nqt / ncores) tiles each (snake order over the costs)
            nc = len(self.cores)
            lists = [[] for _ in range(nc)]
            for i, qt in enumerate(sorted(range(self.nqt), key=lambda q: -costs[q])):
                r, k = divmod(i, nc)
                lists[k if r % 2 == 0 else nc - 1 - k].append(qt)
            self.lists = lists
            return
        lists = _lpt(costs, len(self.cores))
        used = [i for i, lst in enumerate(lists) if lst]
        self.cores = [self.cores[i] for i in used]
        self.lists = [lists[i] for i in used]

    def _program(self, PASS, qi, wi, hout, hins, rec, cnt, stride=1, samp=1, lst=None, h256=None):
        mesh, nd = self.mesh, self.nd
        cores = self.cores
        P = FusedProgram(mesh, f"sp_idx{PASS}")
        bf, f32, b8, u32 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.uint32
        NS = 3 if PASS < 5 else 2
        pt_bytes = int(self.pt.shape[-1]) * 4
        cb = {}
        for name, dt, pages in (("q", bf, 32), ("w", bf, 8), ("k", b8, 12), ("const", bf, 18), ("relu", f32, 4 * NS),
                                ("acc", f32, 4), ("hout", f32, 8), ("par", f32, 2), ("cls", bf, 32),
                                ("bits", f32, 4), ("sc", f32, 16)):
            cb["cb_" + name] = P.cb(name, cores, dt, pages)
        cb["cb_pt"] = P.cb("pt", cores, u32, 1, page=(pt_bytes + 63) // 64 * 64)
        cb["cb_raw"] = P.cb("raw", cores, u32, 1, page=2048)
        cb["cb_bs"] = P.cb("bs", cores, u32, 1, page=6144 + nd * 2048 + (3 * 32 + 512) * 4 + 32 * 1024)
        cb["cb_rec"] = P.cb("rec", cores, u32, 1, page=8192 + 128)
        named = dict(PASS=PASS, ND=nd, NS=NS, CAP=CAP, STRIDE=stride, SAMP=samp, CAPQ=CAPQ, LISTW=_listw(self.lists), **cb)
        addr = lambda t: t.buffer_address() if t is not None else 0  # noqa: E731
        hin = [addr(h) for h in hins] + [0] * (4 - len(hins))

        def common(chip):
            return [addr(self.cache.idx), addr(self.pt), pt_bytes, addr(qi), addr(wi), addr(idx_consts(mesh)),
                    addr(hout)] + hin + [addr(rec), addr(cnt), self.p0, self.a, self.nv, chip[1], self.nqt,
                                         addr(lst), addr(h256)]

        pc = _per_core_lists(self.lists, cores)
        P.add_role(Role(name="idx", source=f"{KDIR}/idx_pass.cpp", named=named, variants=[Variant(cores)],
                        fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True,
                        unpack_fp32_cbs=(cb["cb_par"], cb["cb_acc"]),
                        common={"ncrisc": common, "brisc": common, "trisc": common},
                        per_core={"ncrisc": pc, "brisc": pc, "trisc": pc}))
        extra = [self.cache.idx, self.pt, qi, wi, idx_consts(mesh)] + [t for t in (hout, rec, cnt, lst, h256)
                                                                       if t is not None]
        return P, extra + list(hins)

    def run(self, qi, wi, keep_hists=False):
        """-> (rec [NU, 2 CAP] uint32 RM, cnt [NU, 16] uint32 RM) per chip; NU = 2 Tp / 32."""
        mesh, Tp = self.mesh, self.Tp
        hins = []
        hists = []
        for PASS in range(1, 5):
            hout = _alloc(mesh, [1, 1, Tp, 32], ttnn.float32, ttnn.TILE_LAYOUT)
            P, ex = self._program(PASS, qi, wi, hout, hins, None, None)
            P.run(extra_tensors=ex)
            if self.nd > 1:
                g = ttnn.all_gather(hout, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear)
                ttnn.deallocate(hout)
            else:
                g = hout
            hins.append(g)
        nu = 2 * self.nqt
        rec = _alloc(mesh, [nu, 2 * CAP], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        cnt = _alloc(mesh, [nu, 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        P, ex = self._program(5, qi, wi, None, hins, rec, cnt)
        P.run(extra_tensors=ex)
        if keep_hists:
            hists = hins
        else:
            for h in hins:
                ttnn.deallocate(h)
        return rec, cnt, hists


    def _resolve(self, phase, lst, h256g, lgs, lout, flag, rec, cnt):
        mesh, nd = self.mesh, self.nd
        cores = self.cores
        P = FusedProgram(mesh, f"sp_res{phase}")
        cb = dict(cb_bs=P.cb("bs", cores, ttnn.uint32, 1, page=16384 + 16 * 2048 * 4))
        named = dict(PHASE=phase, ND=nd, CAP=CAP, CAPQ=CAPQ, LISTW=_listw(self.lists), **cb)
        addr = lambda t: t.buffer_address() if t is not None else 0  # noqa: E731

        def common(chip):
            lg = [addr(t) for t in lgs] + [0] * (3 - len(lgs))
            return [addr(lst), addr(h256g)] + lg + [addr(lout), addr(flag), addr(rec), addr(cnt), self.p0, self.a,
                                                     self.nv, chip[1], self.Tp]

        pc = _per_core_lists(self.lists, cores)
        P.add_role(Role(name="res", source=f"{KDIR}/sel_resolve.cpp", named=named, variants=[Variant(cores)],
                        common={"brisc": common}, per_core={"ncrisc": pc, "brisc": pc, "trisc": pc}))
        P.run(extra_tensors=[t for t in [lst, h256g] + list(lgs) + [lout, flag, rec, cnt] if t is not None])

    def _gather(self, t):
        if self.nd == 1:
            return t
        g = ttnn.all_gather(t, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear)
        ttnn.deallocate(t)
        return g

    def run_v2(self, qi, wi, stats=None):
        """Sampled threshold (4 histogram passes over 1 in SAMP key tiles), candidates (one full scoring pass),
        exact selection among the candidates by their 32-bit keys (4 BRISC programs). Falls back to the 5-pass run if a row's candidates
        do not hold its top-2048 for sure (fewer than 2048, or a list overflow)."""
        mesh, Tp = self.mesh, self.Tp
        hins = []
        for PASS in range(1, 5):
            hout = _alloc(mesh, [1, 1, Tp, 32], ttnn.float32, ttnn.TILE_LAYOUT)
            P, ex = self._program(PASS, qi, wi, hout, hins, None, None, stride=SAMP, samp=SAMP)
            P.run(extra_tensors=ex)
            hins.append(self._gather(hout))
        lst = _alloc(mesh, [Tp, 2 * CAPQ], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        h256 = _alloc(mesh, [1, 1, Tp, 256], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        P, ex = self._program(6, qi, wi, None, hins, None, None, stride=1, samp=SAMP, lst=lst, h256=h256)
        P.run(extra_tensors=ex)
        for h in hins:
            ttnn.deallocate(h)
        if stats is not None and stats.get("dump"):
            stats["lst"] = [ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF for t in ttnn.get_device_tensors(lst)]
            stats["h256"] = [ttnn.to_torch(t).to(torch.int64) for t in ttnn.get_device_tensors(h256)]
        h256g = self._gather(h256)
        lgs = []
        for phase in (1, 2, 3):
            lout = _alloc(mesh, [1, 1, Tp, 256], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            flag = _alloc(mesh, [self.nqt, 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT) if phase == 1 else None
            self._resolve(phase, lst, h256g, lgs, lout, flag, None, None)
            lgs.append(self._gather(lout))
            if phase == 1:
                fl = ttnn.to_torch(ttnn.get_device_tensors(flag)[0]).to(torch.int64)[:, 0]
                nfail = int((fl != 0).sum())
                if stats is not None:
                    stats["v2_fail_tiles"] = nfail
                ttnn.deallocate(flag)
                if nfail:
                    for t in [lst, h256g] + lgs:
                        ttnn.deallocate(t)
                    rec, cnt, _ = self.run(qi, wi)
                    return rec, cnt
        nu = 2 * self.nqt
        rec = _alloc(mesh, [nu, 2 * CAP], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        cnt = _alloc(mesh, [nu, 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self._resolve(4, lst, h256g, lgs, None, None, rec, cnt)
        for t in [lst, h256g] + lgs:
            ttnn.deallocate(t)
        return rec, cnt


class Attention:
    """Sparse attention of the chunk's units over the records: per chip O (unnormalized), m, l."""

    def __init__(self, mesh, cache, pt, Tp: int):
        self.mesh, self.cache, self.pt, self.Tp = mesh, cache, pt, Tp
        self.nu = 2 * (Tp // 32)
        cores = _grid(mesh)
        nc = int(os.environ.get("NEMOCHONK_SP_ATT_CORES", "0")) or len(cores)  # debug: fewer cores
        cores = cores[:nc]
        lists = [list(range(k, self.nu, len(cores))) for k in range(len(cores))]
        used = [i for i, lst in enumerate(lists) if lst]
        self.cores = [cores[i] for i in used]
        self.lists = [lists[i] for i in used]

    def run(self, q16, rec, cnt):
        """q16: [1, 1, 16 Tp, 256] bf16 TILE (rows (query, head), x 1/16). -> O [1,1,16Tp,256] fp32, m, l
        [1,1,16Tp,32] fp32 (TILE)."""
        mesh, cores = self.mesh, self.cores
        R = 16 * self.Tp
        o = _alloc(mesh, [1, 1, R, 256], ttnn.float32, ttnn.TILE_LAYOUT)
        m = _alloc(mesh, [1, 1, R, 32], ttnn.float32, ttnn.TILE_LAYOUT)
        lt = _alloc(mesh, [1, 1, R, 32], ttnn.float32, ttnn.TILE_LAYOUT)
        P = FusedProgram(mesh, "sp_attn")
        bf, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
        pt_bytes = int(self.pt.shape[-1]) * 4
        cb = {}
        for name, dt, pages in (("const", bf, 9), ("q", bf, 64), ("kvrm", bf, 32), ("kv", bf, 32), ("bm", bf, 4),
                                ("s", f32, 4), ("cm", f32, 1), ("m", f32, 9), ("mn", f32, 1), ("l", f32, 9),
                                ("corr", f32, 2), ("p", f32, 2), ("o", f32, 72), ("out", f32, 10)):
            cb["cb_" + name] = P.cb(name, cores, dt, pages)
        cb["cb_meta"] = P.cb("meta", cores, u32, 2, page=64)
        cb["cb_pt"] = P.cb("pt", cores, u32, 1, page=(pt_bytes + 63) // 64 * 64)
        cb["cb_rec"] = P.cb("rec", cores, u32, 1, page=2048 + 64)
        cb["cb_bs"] = P.cb("bs", cores, u32, 1, page=8192 + 64)
        named = dict(CAP=CAP, KPU=int(os.environ.get("NEMOCHONK_SP_KPU", "2")), LISTW=_listw(self.lists), **cb)  # debug knob: 1 or 2
        ac = attn_consts(mesh)
        common = [self.cache.kv.buffer_address(), self.pt.buffer_address(), pt_bytes, q16.buffer_address(),
                  rec.buffer_address(), cnt.buffer_address(), ac.buffer_address(), o.buffer_address(),
                  m.buffer_address(), lt.buffer_address()]
        pc = _per_core_lists(self.lists, cores)
        P.add_role(Role(name="attn", source=f"{KDIR}/attn_unit.cpp", named=named, variants=[Variant(cores)],
                        fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True,
                        unpack_fp32_cbs=(cb["cb_o"], cb["cb_l"], cb["cb_corr"]),  # exact fp32 rescale (attn_unit.cpp)
                        common={"ncrisc": common, "brisc": common, "trisc": common},
                        per_core={"ncrisc": pc, "brisc": pc, "trisc": pc}))
        P.run(extra_tensors=[self.cache.kv, self.pt, q16, rec, cnt, ac, o, m, lt])
        return o, m, lt


def combine(o, m, lt, nd):
    """Per-chip partial of the normalized output: O_c alpha_c / L, alpha_c = exp(m_c - M), L = sum_c alpha_c l_c.
    -> [1, 1, R, 256] fp32 (the chips' partials sum to the attention output)."""
    R = int(o.shape[2])
    m0 = ttnn.slice(m, [0, 0, 0, 0], [1, 1, R, 1])
    l0 = ttnn.slice(lt, [0, 0, 0, 0], [1, 1, R, 1])
    if nd > 1:
        mg = ttnn.all_gather(m0, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear)
        lg = ttnn.all_gather(l0, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear)
        M = None
        for c in range(nd):
            s = ttnn.slice(mg, [0, c, 0, 0], [1, c + 1, R, 1])
            M = s if M is None else ttnn.maximum(M, s)
        L = None
        for c in range(nd):
            s = ttnn.multiply(ttnn.exp(ttnn.maximum(ttnn.subtract(ttnn.slice(mg, [0, c, 0, 0], [1, c + 1, R, 1]), M),
                                                    -80.0)),
                              ttnn.slice(lg, [0, c, 0, 0], [1, c + 1, R, 1]))
            L = s if L is None else ttnn.add(L, s)
        ttnn.deallocate(mg)
        ttnn.deallocate(lg)
    else:
        M, L = m0, l0
    alpha = ttnn.exp(ttnn.maximum(ttnn.subtract(m0, M), -80.0))  # (empty chips: m = -1e30)
    scale = ttnn.divide(alpha, ttnn.maximum(L, 1e-30))
    return ttnn.multiply(o, scale)


def sparse_attention(mesh, cache, pt, q, qI, wI, p0: int, a: int, n_valid: int, keep=None):
    """q: [1,1,Tp,4096] bf16 TILE, qI [1,1,Tp,512], wI [1,1,Tp,32] (the chunk's tile-aligned rows from p0; rows
    a .. a + n_valid - 1 real). -> per-chip partial attention output [1,1,Tp,4096] (fp32; sum over chips = output).
    keep: optional dict receiving the records / counts (tests)."""
    nd = mesh.shape[1]
    Tp = int(q.shape[2])
    prof = PROF if os.environ.get("NEMOCHONK_SP_PROF") else None
    if prof is not None:
        import time

        ttnn.synchronize_device(mesh)
        t0 = time.time()
    idx = Indexer(mesh, cache, pt, p0, a, n_valid, Tp)
    if os.environ.get("NEMOCHONK_SP_IDX", "v2") == "v2":
        st = {"dump": keep is not None and keep.get("dump")}
        rec, cnt = idx.run_v2(qI, wI, stats=st)
        if keep is not None:
            keep.update({k: v for k, v in st.items() if k in ("lst", "h256")})
        hists = []
        if keep is not None:
            keep["v2_fail_tiles"] = st.get("v2_fail_tiles")
    else:
        rec, cnt, hists = idx.run(qI, wI, keep_hists=keep is not None)
    if prof is not None:
        ttnn.synchronize_device(mesh)
        t1 = time.time()
        prof["indexer"] = prof.get("indexer", 0.0) + t1 - t0
    q16 = ttnn.reshape(ttnn.multiply(q, 1.0 / 16.0), [1, 1, 16 * Tp, 256])
    att = Attention(mesh, cache, pt, Tp)
    o, m, lt = att.run(q16, rec, cnt)
    if prof is not None:
        ttnn.synchronize_device(mesh)
        t2 = time.time()
        prof["attention"] = prof.get("attention", 0.0) + t2 - t1
    if keep is not None:
        keep.update(rec=rec, cnt=cnt, o=o, m=m, l=lt, hists=hists)
        if keep.get("dump"):  # debug: Q intact after the attention, and a second run identical
            keep["q16_after"] = ttnn.to_torch(ttnn.get_device_tensors(q16)[0]).float()
            o2, m2, l2 = att.run(q16, rec, cnt)
            keep["rerun_same"] = [bool(torch.equal(ttnn.to_torch(ttnn.get_device_tensors(x)[c]),
                                                   ttnn.to_torch(ttnn.get_device_tensors(y_)[c])))
                                  for x, y_ in ((o, o2), (m, m2), (lt, l2)) for c in range(nd)]
            for t in (o2, m2, l2):
                ttnn.deallocate(t)
    else:
        ttnn.deallocate(rec)
        ttnn.deallocate(cnt)
    ttnn.deallocate(q16)
    y = combine(o, m, lt, nd)
    if keep is None:
        ttnn.deallocate(o)
        ttnn.deallocate(m)
        ttnn.deallocate(lt)
    y = ttnn.reshape(y, [1, 1, Tp, 4096])
    if prof is not None:
        ttnn.synchronize_device(mesh)
        prof["combine"] = prof.get("combine", 0.0) + time.time() - t2
    return y
