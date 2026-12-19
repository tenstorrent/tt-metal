# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_FZD=1 (default OFF, read at call time): fewer programs in the MTP drafter's trace B2 (lane fz_drafter).

Every lever here keeps the stock kernels, their arguments and their order of arithmetic; it only places programs that do not depend on
each other side by side in ONE program (ttnn.merge_program_descriptors, disjoint cores), or drops glue whose result nothing reads. So
every value the drafter writes is bit-identical to the stock B2. Sub-switches (each "1" unless set to "0"; only read with DSV41_FZD=1):
  DSV41_FZD_COMB: the deferred mHC comb Sinkhorn of the drafter's fronts (tt/comb_defer.py) rides on idle cores of the next drafter
      program that can host it (the attention's cache-row write, the MoE tail) instead of running alone after the sub-layer.
  DSV41_FZD_WM: write_main's three per-stage qk_heads programs as one program, and its three cache-row writes as one.
  DSV41_FZD_LANE: the attention-side mHC expand of a drafter stage fused into its FFN-side front (DSV41MHC.expand_front, the LANEFUSE
      program of tt/mhc_lane.py: bit-identical to mhc_expand3 + mhc_mixes_cn) where it applies (T <= 16 rows: B=4 and B=8).
  DSV41_FZD_GLUE: draft_full reuses the draft state built by write_main_full (it already holds the rows' frontier positions) instead of
      building the frontier rows again for nothing.
"""

import os

import ttnn

_ACTIVE = [0]


def on(name=None):
    if os.environ.get("DSV41_FZD", "0") != "1":
        return False
    return name is None or os.environ.get(f"DSV41_FZD_{name}", "1") == "1"


class stage:
    """context of one drafter stage forward: comb jobs posted by its fronts may be hosted by its programs"""

    def __enter__(self):
        _ACTIVE[0] += 1
        return self

    def __exit__(self, *exc):
        _ACTIVE[0] -= 1
        return False


def active():
    return _ACTIVE[0] > 0


def host_comb(md, io, prog):
    """(io, prog) with the pending comb job of the current drafter stage on idle cores of ``prog`` (unchanged when off / none pending)"""
    if not (on("COMB") and active()):
        return io, prog
    from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as _CD

    return _CD.host_prog(md, io, prog)


def _grid_n(md):
    g = md.compute_with_storage_grid_size()
    return int(g.x) * int(g.y)


def _merge(progs):
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _hash

    m = ttnn.merge_program_descriptors(progs)
    m.custom_program_hash = _hash(0xFD1, tuple(p.custom_program_hash for p in progs))
    return m


def _run_groups(md, parts, ncores):
    """parts: [(core_base -> (io, prog))] builders; consecutive builders share one program while their cores fit the grid"""
    total = _grid_n(md)
    i = 0
    while i < len(parts):
        base, grp = 0, []
        while i < len(parts) and base + ncores[i] <= total:
            grp.append(parts[i](base))
            base += ncores[i]
            i += 1
        if not grp:  # one part alone does not fit at base 0: impossible for the stock builders, which assert it
            grp.append(parts[i](0))
            i += 1
        if len(grp) == 1:
            ttnn.generic_op(*grp[0])
        else:
            io = [t for g in grp for t in g[0][:-1]] + [grp[-1][0][-1]]
            ttnn.generic_op(io, _merge([g[1] for g in grp]))


def qk_heads_many(kvns, q, ch, sh, users):
    """[qk_heads(kv, q, ch, sh, users) for kv in kvns] in as few programs as fit (each on its own cores, stock kernels and jobs)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads_desc, qk_heads_ncores

    md = q.device()
    outs, parts = [], []
    for kv in kvns:

        def build(base, kv=kv):
            io, prog, out = qk_heads_desc(kv, q, ch, sh, users, core_base=base)
            outs.append(out)
            return io, prog

        parts.append(build)
    _run_groups(md, parts, [qk_heads_ncores(users)] * len(kvns))
    return outs


def kv_rows_write_many(jobs):
    """jobs: [(cache, src, idxs, pt, groups)] -> the kv_rows_write of each, in as few programs as fit"""
    from models.demos.blackhole.deepseek_v41_flash.tt.draft_fused import kv_rows_write_desc

    md = jobs[0][1].device()
    parts = [lambda base, j=j: kv_rows_write_desc(*j, core_base=base) for j in jobs]
    _run_groups(md, parts, [len(j[4]) for j in jobs])
