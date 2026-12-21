# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MK.1: the body of tests/perf/test_mk1_compress.py (reloaded by the test on every run: the resident keeps test
modules imported, DS41-596). SR.2's harness (tests/perf/sr2_lib.py: both sides' KV caches and states allocated once,
A B / B A interleaved rounds, program-cache misses refused while measuring), with the sides "before" (PW.1's
packed_glued.GluedCall._compress as committed at 97f91b31abd: the chip's own rows x its mesh_partition'ed part of the
keep before own_records and the SP gather) and "after" (MK.1: own rows encoded as they are, gathered, the padding rows
zeroed by the record move's keep), both COMPRESS_KV_SERVED=bfp4_rows. ``_compress`` itself is timed: host = its wall
in Python (launches included; clean rounds, no profiler), device = the slowest chip's sum of the program ns of the
device operations it launched (profiled rounds, testing/profiler rt records), per chunk (every KV source layer)."""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import statistics
import time

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
SHIFT = 4096
SIDES = ("before", "after")
LOG: list = []  # one entry a _compress call: [host ns, first device-operation id, last + 1]


def old_compress(self, block, x):
    """packed_glued.GluedCall._compress at 97f91b31abd (PW.1: the keep's per-chip part before the gather)."""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.ccl import dealloc
    from models.demos.deepseek_v41_flash_d_p.tt.common import DRAM, SP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.compressor import own_records
    from models.demos.deepseek_v41_flash_d_p.tt.cores import sub_cores, to_rm

    pk, m, comp, i = self.pk, self.model, block.compressor, block.layer
    need, los = [], {}
    for r in pk.segs:
        pk.enter(r)
        lo = m.write_from(r.start)
        pk.leave(r)
        if lo < r.run_end:
            assert lo == max(int(r.start), int(r.seg.gws)), (lo, r.seg)
            need.append(r)
            los[id(r)] = lo
    if not need:
        return
    ckv, k = comp(x, self.starts)
    fmts = {r.state.compress[i].ckv.bfp4_served for r in need}
    assert len(fmts) == 1
    records = fmts.pop()
    gk = self._gather_sp(k)
    geo = comp.tables.geo
    n = int(gk.shape[-2])
    keep = self._ckeep(n)
    rms = []
    if records:
        sp = int(self.model.mesh.shape[SP_AXIS])
        own_keep = ttnn.mesh_partition(keep, dim=2, cluster_axis=SP_AXIS, memory_config=DRAM) if sp > 1 else keep
        mk = ttnn.multiply(ckv, own_keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(ckv))
        if own_keep is not keep:
            dealloc(own_keep)
        rec = own_records(mk)
        dealloc(mk)
        gc = self._gather_sp(rec)
        if gc is not rec:
            dealloc(rec)
        rms.append(gc)
    else:
        gc = self._gather_sp(ckv)
    for g in (gk,) if records else (gc, gk):
        mm_ = ttnn.multiply(g, keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(g))
        rm = to_rm(mm_, memory_config=DRAM)
        if rm is not mm_:
            dealloc(mm_)
        rms.append(rm)
    js = {id(r): j for j, r in enumerate(self.geo.segs)}
    plain = [(r, js[id(r)]) for r in need]
    if not (self.fast and len(plain) > 1 and self._glued_write(i, rms, plain, geo)):
        for r, j in plain:
            idx = self._srv(geo, j)
            caches = r.state.compress[i]
            for rm, cache in zip(rms, (caches.ckv, caches.index_k)):
                assert cache.table is None
                cache.write(rm, los[id(r)], r.run_end, idx=idx)
    for rm in rms:
        dealloc(rm)
    for t, g in ((gc, ckv), (gk, k)):
        if g is not t:
            dealloc(g)
    dealloc(ckv)
    dealloc(k)


def _timed(fn):
    import ttnn

    def call(self, block, x):
        i0 = ttnn._ttnn.get_device_operation_id()
        t0 = time.perf_counter_ns()
        out = fn(self, block, x)
        LOG.append([time.perf_counter_ns() - t0, i0, ttnn._ttnn.get_device_operation_id()])
        return out

    return call


def _device_ms(log: list, recs: dict) -> float:
    """The slowest chip's program ns over every id the logged calls launched, ms."""
    per = {}
    for _, i0, i1 in log:
        for i in range(i0, i1 + 1):
            for c, e in (recs.get(i) or recs.get(str(i)) or {}).items():
                per[c] = per.get(c, 0.0) + float(e[0])
    return max(per.values(), default=0.0) / 1e6


def _q(xs):
    xs = sorted(xs)
    if not xs:
        return {}
    k = lambda p: xs[min(len(xs) - 1, int(round((len(xs) - 1) * p)))]  # noqa: E731
    return {"med": round(statistics.median(xs), 4), "p25": round(k(0.25), 4), "p75": round(k(0.75), 4), "n": len(xs)}


def main(mesh_device, monkeypatch):
    import ttnn
    from models.demos.common.bringup.testing.profile import cache_entries, misses_allowed, warm_up
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SPos
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import sr2_lib
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt import packed_glued as PG
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cells = [c.split("|") for c in os.environ.get("MK1_CELLS", "4x2k|1024000,8x1k|1024000").split(",") if c.strip()]
    cells = [(c, int(h)) for c, h in cells]
    runs = int(os.environ.get("MK1_RUNS", "8"))
    walls_n = int(os.environ.get("MK1_WALLS", "12"))
    out = os.environ.get("MK1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/mk1/summary.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max(len(L.CASES[c]) for c, _ in cells)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SPos._runtime(mesh_device, layers, CHUNK, want)
    sr2_lib._light_desc(monkeypatch)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    impl = {"before": _timed(old_compress), "after": _timed(PG.GluedCall._compress)}
    orig = PG.GluedCall._compress
    hmax = max(h for _, h in cells)
    text = PositionGolden(S, (nmax - 1) * SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    mesh = mesh_device
    it = [0]
    summary = {"cells": {}, "layers": list(layers), "runs": runs, "walls": walls_n}
    kvs, sts = {}, {}
    try:
        for side in SIDES:
            with _pc.switch("COMPRESS_KV_SERVED", "bfp4_rows"):
                kvs[side] = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
                sts[side] = [runtime.state(kvs[side], k) for k in range(nmax)]

        def run(side, case, h, prev, prof=False):
            lens = L.CASES[case]
            n = len(lens)
            order = [(k + it[0]) % n for k in range(n)]
            segs, ids_l, csts = [], [], []
            for k in order:
                s = h - (lens[k] if prev else 0)
                segs.append(Segment(k, s, s + lens[k], None))
                ids_l.append(text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
                csts.append(sts[side][k])
            desc = GluedChunk(CHUNK, tuple(segs)) if case != "4x2k" else ChunkDescriptor.packed(CHUNK, segs)
            inp = PD.make_input(mesh, desc, ids_l)
            model.sync()
            res = None
            if prof:
                profiler.enable(mesh, rt=True, calls=True)
                profiler.set_layer(None)
            LOG.clear()
            t0 = time.time()
            try:
                ids = PD.ids_from_input(mesh, inp, desc)
                PD.run_chunk(model, desc, ids, csts, layers, last=False, inp=inp)
                model.sync()
                wall = (time.time() - t0) * 1e3
                if prof:
                    profiler.signpost("end")
                    profiler.finish_rt()
                    res = profiler.result()
            finally:
                if prof:
                    profiler.disable()
                ttnn.deallocate(inp)
            return wall, res, [list(x) for x in LOG]

        def one(side, case, h, prof=False):
            with contextlib.ExitStack() as es:
                es.enter_context(_pc.switch("COMPRESS_KV_SERVED", "bfp4_rows"))
                es.enter_context(packed("on"))
                es.enter_context(_pc.switch("PACKED_GLUED", "on"))
                PG.GluedCall._compress = impl[side]
                try:
                    run(side, case, h, True)
                    return run(side, case, h, False, prof=prof)
                finally:
                    PG.GluedCall._compress = orig

        for case, h in cells:
            tag = f"{case}_p{h}"

            def pair():
                ws = [one(side, case, h)[0] for side in SIDES]
                it[0] += 1
                return round(sum(ws), 1)

            wu = warm_up(mesh, pair)
            assert wu["warm"], f"{tag}: not warm"
            e0 = cache_entries(mesh)
            misses_allowed(mesh, False)
            d = {s: {"wall": [], "host": [], "calls": [], "device": [], "pwall": []} for s in SIDES}
            try:
                for r in range(walls_n):
                    for side in SIDES if r % 2 == 0 else SIDES[::-1]:
                        w, _, log = one(side, case, h)
                        d[side]["wall"].append(round(w, 3))
                        d[side]["host"].append(round(sum(x[0] for x in log) / 1e6, 4))
                        d[side]["calls"].append(len(log))
                    it[0] += 1
                for r in range(runs):
                    for side in SIDES if r % 2 == 0 else SIDES[::-1]:
                        w, res, log = one(side, case, h, prof=True)
                        d[side]["device"].append(round(_device_ms(log, res.get("rt_records") or {}), 4))
                        d[side]["pwall"].append(round(w, 3))
                    it[0] += 1
            finally:
                misses_allowed(mesh, True)
            e1 = cache_entries(mesh)
            cell = {"program_cache_entries": [e0, e1]}
            for side in SIDES:
                cell[side] = {k: _q(v) for k, v in d[side].items() if k != "calls"}
                cell[side]["calls_a_chunk"] = sorted(set(d[side]["calls"]))
                cell[side]["raw"] = d[side]
            pr = lambda k: [b - a for a, b in zip(d["before"][k], d["after"][k])]  # noqa: E731
            cell["paired_after_minus_before"] = {k: _q(pr(k)) for k in ("wall", "host", "device")}
            summary["cells"][tag] = cell
            for side in SIDES:
                c = cell[side]
                print(
                    f"MK1 {tag} {side}: _compress host {c['host']} ms, device {c['device']} ms, chunk wall "
                    f"{c['wall']} ms, calls {c['calls_a_chunk']}",
                    flush=True,
                )
            print(f"MK1 {tag} paired after-before: {cell['paired_after_minus_before']} cache {e0}->{e1}", flush=True)
            with open(out, "w") as f:
                json.dump(summary, f, indent=1)
    finally:
        PG.GluedCall._compress = orig
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        for side in list(kvs):
            sr2_lib._free(runtime, kvs[side])
    metrics.record("mk1_summary", out)
    print(f"MK1 summary -> {out}", flush=True)
