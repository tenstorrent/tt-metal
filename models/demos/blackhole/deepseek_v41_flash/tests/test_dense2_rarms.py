# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dense2 (opt2), full 4x8 mesh: router weight-stream arms against the deployed router (bit-exact candidates, all call-time switches).

dense2 j1 [M]: in router + shared expert (DSV41_ROUTER_SHARED_SEQ=1) the router's 3.9 MB gate weight lands at ~20 us (~200 GB/s) and every
reader's landing time follows the row of the 6 x 10 router rectangle. Arms (D2A_ARMS, names below): DSV41_ROUTER_STREAM (every block in flight),
DSV41_ROUTER_NOCSWAP (reader on NOC 0, writer on NOC 1), DSV41_ROUTER_LAYOUT wide / wide_lo (the 60 cores over 9 columns x 7 rows) and
combinations. T <= 16: router + shared expert as one program (tt/router_shared.run), T = 24: the router alone (chained split-K; the layout
arms do not apply there and are skipped).

test_d2_rarms      : per T, FIRST the deployed program run D2A_RERUNS (6) times against its first run (D2DET line: shared partial valid rows / pad
                     rows, router weights / ids, per chip; SkinnyShared alone too), then every arm's shared-expert partial (rows < T), router weights and ids of every chip compared bit for bit with the
                     deployed arm (plus the deployed arm against itself, full tile), then the traced wall per call, arms alternated D2A_ALT
                     times. D2A lines + FD_OUT/d2_rarms.json.
test_d2_rarms_prof : eager calls of every arm at D2A_PT (8) under the device profiler (zones RR_ALL etc. per core), D2A_REPS each.
"""

import json
import os
import statistics

for _k, _v in (
    ("DSV41_ROUTER", "fused2"),
    ("DSV41_ROUTER_S", "5"),
    ("DSV41_ROUTER_SHARED", "1"),
    ("DSV41_ROUTER_SHARED_SEQ", "1"),
    ("DSV41_ROUTER_T24_S", "5"),
    ("DSV41_ROUTER_T24_CHAIN", "1"),
    ("DSV41_DENSE_PLACE", "1"),
    ("DSV41_DENSE_RECT", "1"),
    ("DSV41_SKINNY_SHARED", "1"),
):
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_dense2_router import _chips, _wall  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_router_v2 import make_gate  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared  # noqa: E402

OUT = os.environ.get("FD_OUT", "/tmp/d2_rarms")
DIM = 5120
KEYS = (
    "DSV41_ROUTER_STREAM",
    "DSV41_ROUTER_NOCSWAP",
    "DSV41_ROUTER_LAYOUT",
    "DSV41_ROUTER_RBANK",
    "DSV41_ROUTER_WBFP8",
)
ARMDEF = {
    "prod": {},
    "stream": {"DSV41_ROUTER_STREAM": "1"},
    "swap": {"DSV41_ROUTER_NOCSWAP": "1"},
    "swap_stream": {"DSV41_ROUTER_NOCSWAP": "1", "DSV41_ROUTER_STREAM": "1"},
    "wide": {"DSV41_ROUTER_LAYOUT": "wide"},
    "wide_stream": {"DSV41_ROUTER_LAYOUT": "wide", "DSV41_ROUTER_STREAM": "1"},
    "wide_lo": {"DSV41_ROUTER_LAYOUT": "wide_lo"},
    "wide_swap": {"DSV41_ROUTER_LAYOUT": "wide", "DSV41_ROUTER_NOCSWAP": "1"},
    "wide_swap_stream": {"DSV41_ROUTER_LAYOUT": "wide", "DSV41_ROUTER_NOCSWAP": "1", "DSV41_ROUTER_STREAM": "1"},
    "rbank_swap": {"DSV41_ROUTER_RBANK": "1", "DSV41_ROUTER_NOCSWAP": "1"},
    # with the (not bit-exact) bfp8 gate weight: does the layout gain add to the bfp8 gain (bits vs prod are expected to differ)
    "rb8": {"DSV41_ROUTER_WBFP8": "1"},
    "wide_lo_rb8": {"DSV41_ROUTER_LAYOUT": "wide_lo", "DSV41_ROUTER_WBFP8": "1"},
}


def _arms():
    a = [v for v in os.environ.get("D2A_ARMS", ",".join(ARMDEF)).split(",") if v]
    assert a[0] == "prod" and all(v in ARMDEF for v in a), a
    return a


def _set(arm):
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(ARMDEF[arm])


def _setup(md, T, seed=5):
    torch.manual_seed(seed)
    bf = lambda *s: (torch.randn(*s) * 0.03).bfloat16().float()
    sk = SkinnyShared(md, bf(1, 1, DIM, 2304), bf(1, 1, DIM, 2304), bf(1, 1, 2304, DIM))
    gate, _ = make_gate(md, int(os.environ.get("D2A_LAYER", "2")), T)
    h = ttnn.from_torch(
        (torch.randn(1, 1, T, DIM) * 1.5).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    return sk, gate, h


def _call(gate, sk, h, T):
    """-> (part or None, weights, ids)"""
    if T <= 16:
        got = RS.run(gate, sk, h, T)
        assert got is not None
        part, (w, i) = got
        return part, w, i
    w, i = gate._forward_fused2(h)
    return None, w, i


def _applies(arm, T):
    return T <= 16 or "DSV41_ROUTER_LAYOUT" not in ARMDEF[arm]


def _host(outs, T):
    part, w, i = outs
    got = [None if part is None else [c[..., :T, :] for c in _chips(part)], _chips(w), _chips(i)]
    full = None if part is None else _chips(part)
    for t in outs:
        if t is not None:
            ttnn.deallocate(t)
    return got, full


def _eq(a, b):
    if a is None:
        return None
    return all(torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16)) for x, y in zip(a, b))


def _cmp_part(a, b, T):
    """two runs' shared-expert partials (lists of per-chip [1,1,32,5120] bf16): differing elements in the valid rows (< T) and in the pad rows
    (>= T, never written by the program), chips with a valid-row difference, max |diff| over the valid rows"""
    nv = npd = chips = 0
    mx = 0.0
    for x, y in zip(a, b):
        xi, yi = x.contiguous().view(torch.int16), y.contiguous().view(torch.int16)
        dv = int((xi[..., :T, :] != yi[..., :T, :]).sum())
        nv += dv
        npd += int((xi[..., T:, :] != yi[..., T:, :]).sum())
        if dv:
            chips += 1
            mx = max(mx, float((x[..., :T, :].float() - y[..., :T, :].float()).abs().max()))
    return dict(valid_rows_diff_elems=nv, valid_rows_diff_chips=chips, valid_rows_max_abs=mx, pad_rows_diff_elems=npd)


def _determinism(md, gate, sk, h, T, reruns):
    """the deployed program run ``reruns`` times (fresh output buffers, as in production), every run against the first: shared-expert partial
    (valid rows / pad rows separately), router weights, router ids, per chip. T <= 16 also SkinnyShared alone (not merged with the router),
    to tell the merged program from the shared expert itself. -> dict (D2DET line)."""
    _set("prod")
    out = dict(T=T, reruns=reruns)
    progs = [("merged" if T <= 16 else "router_alone", lambda: _call(gate, sk, h, T))]
    if T <= 16:
        progs.append(("shared_alone", lambda: (sk(h, T), None, None)))
    for name, fn in progs:
        first, rs = None, []
        for _ in range(reruns):
            outs = fn()
            ttnn.synchronize_device(md)
            cur = [None if t is None else _chips(t) for t in outs]
            for t in outs:
                if t is not None:
                    ttnn.deallocate(t)
            if first is None:
                first = cur
                continue
            r = {}
            if cur[0] is not None:
                r.update(_cmp_part(first[0], cur[0], T))
            if cur[1] is not None:
                r["weights_identical"] = _eq(first[1], cur[1])
                r["ids_identical"] = _eq(first[2], cur[2])
            rs.append(r)
        agg = dict(runs_compared=len(rs))
        if rs and "valid_rows_diff_elems" in rs[0]:
            agg["valid_rows_repeatable"] = all(r["valid_rows_diff_elems"] == 0 for r in rs)
            agg["valid_rows_diff_elems_max"] = max(r["valid_rows_diff_elems"] for r in rs)
            agg["valid_rows_diff_chips_max"] = max(r["valid_rows_diff_chips"] for r in rs)
            agg["valid_rows_max_abs"] = max(r["valid_rows_max_abs"] for r in rs)
            agg["pad_rows_repeatable"] = all(r["pad_rows_diff_elems"] == 0 for r in rs)
            agg["pad_rows_diff_elems_max"] = max(r["pad_rows_diff_elems"] for r in rs)
        if rs and "weights_identical" in rs[0]:
            agg["router_weights_repeatable"] = all(r["weights_identical"] for r in rs)
            agg["router_ids_repeatable"] = all(r["ids_identical"] for r in rs)
        out[name] = agg
    return out


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384, "trace_region_size": 200_000_000}], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_rarms(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    arms = _arms()
    alt = int(os.environ.get("D2A_ALT", "3"))
    res, ok, det_ok = {}, True, True
    reruns = int(os.environ.get("D2A_RERUNS", "6"))
    for T in [int(t) for t in os.environ.get("D2A_T", "4,6,8,12,16,24").split(",") if t]:
        sk, gate, h = _setup(md, T)
        # FIRST: is the deployed program itself repeatable run to run? (j1: the merged shared partial, compared over the whole tile, differed
        # at T = 6 / 8 / 12 between two runs; the pad rows are never written)
        try:
            det = _determinism(md, gate, sk, h, T, reruns)
        except Exception as e:  # report and go on with the arms
            det = dict(T=T, error=repr(e))
            det_ok = False
        print("D2DET " + json.dumps(det), flush=True)
        for k in ("merged", "router_alone", "shared_alone"):
            d = det.get(k, {})
            det_ok &= d.get("valid_rows_repeatable", True) and d.get("router_weights_repeatable", True)
            det_ok &= d.get("router_ids_repeatable", True)
        live = [a for a in arms if _applies(a, T)]
        ref = full0 = None
        bits = {}
        for a in ["prod"] + live:
            _set(a)
            outs = _call(gate, sk, h, T)
            ttnn.synchronize_device(md)
            got, full = _host(outs, T)
            if ref is None:
                ref, full0 = got, full
                continue
            e = [_eq(x, y) for x, y in zip(ref, got)]
            if a == "prod":  # the deployed arm against itself: run-to-run determinism (full 32-row tile and rows < T)
                bits["prod_rerun"] = dict(part_rows=e[0], part_full=_eq(full0, full), weights=e[1], ids=e[2])
            else:
                bits[a] = dict(part=e[0], weights=e[1], ids=e[2])
                if "rb8" not in a:  # (the bfp8 arms differ from prod by design; their bits are reported, not asserted)
                    ok &= all(v is not False for v in e)
        walls = {a: [] for a in live}

        def loop():
            for t in _call(gate, sk, h, T):
                if t is not None:
                    ttnn.deallocate(t)

        for _ in range(alt):
            for a in live:
                _set(a)
                walls[a].append(_wall(md, loop))
        _set("prod")
        base = statistics.median(walls["prod"])
        r = dict(T=T, merged=T <= 16, prod_us=round(base, 2), determinism=det, bits=bits, arms={})
        for a in live:
            m = statistics.median(walls[a])
            r["arms"][a] = dict(us=round(m, 2), saving_us=round(base - m, 2), walls=[round(v, 2) for v in walls[a]])
        res[f"T{T}"] = r
        print("D2A " + json.dumps(r), flush=True)
        ttnn.deallocate(h)
    json.dump(res, open(os.path.join(OUT, "d2_rarms.json"), "w"), indent=1)
    print("D2DET_SUMMARY deployed_valid_outputs_repeatable=" + str(det_ok), flush=True)
    print("D2A_DONE ok=" + str(ok), flush=True)
    assert ok


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_rarms_prof(mesh_device):
    md = mesh_device
    arms = _arms()
    for T in [int(t) for t in os.environ.get("D2A_PT", "8").split(",") if t]:
        sk, gate, h = _setup(md, T)
        for a in arms:
            if not _applies(a, T):
                continue
            _set(a)
            for t in _call(gate, sk, h, T):  # warm-up (compile), zones dropped by the drain below
                if t is not None:
                    ttnn.deallocate(t)
            ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            for _ in range(int(os.environ.get("D2A_REPS", "2"))):
                for t in _call(gate, sk, h, T):
                    if t is not None:
                        ttnn.deallocate(t)
                ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            print(f"D2A_PROF_DONE T={T} arm={a}", flush=True)
        _set("prod")
        ttnn.deallocate(h)
