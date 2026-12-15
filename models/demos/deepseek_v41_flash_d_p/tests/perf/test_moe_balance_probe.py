# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MB.1 (OWNER 2026-12-15, investigation only, no model / fork / settings change): how unevenly real traffic spreads
the routed rows over the 384 experts and the 32 chips (12 experts a chip, 96 a mesh column), what the imbalance costs
a chunk, whether packing several requests in a chunk evens it, and the ranked options.

Traffic: the agentic_cc text (BRINGUP_POS_TOKENS), 8 regions of MB1_CHUNKS x 1024 tokens (region r starts at text
token r x MB1_STRIDE; each region is one request with its own slot). Every packing reads exactly the same tokens:

    8x1k  chunk j: lane k = region k, its tokens [j 1024, (j + 1) 1024)
    4x2k  chunk j: lane k = region k + 4 (j // (J/2)), tokens [(j % (J/2)) 2048, + 2048)
    1x8k  chunk j: region j // (J/8), tokens [(j % (J/8)) 8192, + 8192)

so each request advances chunk by chunk as in serving (the previous chunk is the same requests' previous part), and a
region's position is MB1_POS + its offset (histories 131072 and 1024000; the KV below MB1_POS is the fresh slot's, as
the ladder's). The first half of each region's tokens is the "train" half (placement / replica tables are learned on
it), the second half the held-out "test" half.

Per chunk (the gate's packed env, DECODER_SKIP=decode, one load: layers 0-20):
- routing: after each MoE layer's routed_experts_combine call the head's counts (per expert, global ids) and the chip's
  expert ids are read back (a diagnostic read in the test only; the model is unchanged);
- one profiled MoE layer a chunk (rotating, so every layer is profiled across the chunks): MI.1's split under the
  real-time profiler (per program, per chip; device clock): ``rec`` = routed_experts_combine again on the same inputs
  behind an eltwise filler (DS41-248; bit-identical outputs), ``flat`` = the flat routed expert alone on the same rows
  after the layer (each chip's own expert work, no cross-chip coupling: the load balance in device time);
- MB1_RT chunks a cell are run a second time with no reads, under the real-time profiler (MoE programs only: moe_head /
  sparse_dispatch_2d / routed_experts_combine / moe_tail per chip and layer): the in-chunk dispatch / combine time of
  the slowest chip against the mean chip.

    BRINGUP_CHUNK=8192 <the gate's packed env> BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_moe_balance_probe.py

Writes results/MB.1_probe.json (the summary: every table of results/MB.1_report.md) and the raw record (gzipped; under
500 KB in results/, else MB1_OUT or /scratch/$USER/mb1/mb1_raw.json.gz). ``analyse(raw)`` is pure Python + numpy.
"""

from __future__ import annotations

import gzip
import importlib
import json
import math
import os
import random
import statistics
import time

import pytest

H, I_DIM, N_EXPERTS, TOPK = 5120, 2304, 384, 6
CASES = ("1x8k", "4x2k", "8x1k")
N_REGIONS = 8
TILE = 32
# MI.1's per-chip fit of the flat op alone on real routing (640 chip-layers, R^2 0.907): the fallback cost model
MI1_FIT = (77.0, 29.8, 4.16)
MI1_COMBINE_EXPOSED_US = 80.0
HEAD_REMAP_US = 50.0  # DS41-305: remap_replicas' count + split + route-word patch on the routing chain, a layer

BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "MB1_POS",
    "MB1_CASES",
    "MB1_CHUNKS",
    "MB1_STRIDE",
    "MB1_RT",
    "MB1_REPS",
    "MB1_PROF",
    "MB1_OUT",
)
BATCH_POS_VARS = ("MB1_POS",)
BATCH_LAYERS = "executed"


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


def _med(xs):
    return statistics.median(xs) if xs else 0.0


def lanes(case: str, j: int, n_chunks: int) -> list:
    """[(region, token offset in the region, length)] of chunk j of a cell (see the module docstring)."""
    assert n_chunks % N_REGIONS == 0, "MB1_CHUNKS must be a multiple of 8"
    if case == "8x1k":
        return [(k, j * 1024, 1024) for k in range(8)]
    if case == "4x2k":
        half = n_chunks // 2
        return [(k + 4 * (j // half), (j % half) * 2048, 2048) for k in range(4)]
    if case == "1x8k":
        per = n_chunks // 8
        return [(j // per, (j % per) * 8192, 8192)]
    raise ValueError(case)


def is_train(case: str, j: int, n_chunks: int) -> bool:
    """The chunk's tokens lie in the first half of each of its regions."""
    return all(off < n_chunks * 512 for _, off, _ in lanes(case, j, n_chunks))


# ------------------------------------------------------------------------------------------------------- the test
@pytest.mark.timeout(3 * 3600)
def test_moe_balance_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import torch

    import ttnn
    from models.demos.common.bringup.core import metrics
    from models.demos.common.bringup.testing import batch
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.common.bringup.testing.profile import PositionGolden
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.cores import sub_cores
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    _pc = importlib.reload(_pc)
    MI = importlib.reload(
        importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_moe_combine_probe")
    )
    S = spec()
    CHUNK = _pc.CHUNK
    assert int(S.data["target"]["chunk"]) == CHUNK == 8192, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "run with DS41_DECODER_SKIP=decode (the serving path's mode)"
    from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler

    require_realtime_profiler("MB.1's program times")

    cases = _env_list("MB1_CASES", CASES)
    poss = [int(x) for x in _env_list("MB1_POS", ["131072", "1024000"])]
    J = int(os.environ.get("MB1_CHUNKS", "16"))
    stride = int(os.environ.get("MB1_STRIDE", "131072"))
    n_rt = int(os.environ.get("MB1_RT", "2"))
    reps = int(os.environ.get("MB1_REPS", "3"))
    prof_on = os.environ.get("MB1_PROF", "1") != "0"
    assert J % N_REGIONS == 0 and J * 1024 <= stride
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    assert max(poss) + J * 1024 <= want, f"MB1_POS + MB1_CHUNKS x 1024 past the slots' {want}"
    monkeypatch.setitem(S.data["target"], "seq", want)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(N_REGIONS))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    saved_state = model.state
    text = PositionGolden(S, (N_REGIONS - 1) * stride + J * 1024, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    states = [runtime.state(kv, r) for r in range(N_REGIONS)]

    dev_ids = [int(d) for d in mesh_device.get_device_ids()]
    d2c = {d: c for c, d in enumerate(dev_ids)}
    n_chips = len(dev_ids)
    mesh_shape = [int(v) for v in mesh_device.shape]
    win = MI._Window(mesh_device, d2c)
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    mb = ttnn.bringup.ds41.moe_block
    real_rec, real_layer = mb.routed_experts_combine, model.layer
    fill_src = ttnn.full(
        [1, 1, 4096, H], 1.0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=DRAM
    )

    def filler(n=12):
        """~3-4 ms of eltwise device work ahead of a measured window (DS41-248): no matmul (rule 18)."""
        sc = sub_cores(mesh_device)
        for _ in range(n):
            t = ttnn.add(fill_src, fill_src, memory_config=DRAM, **({"sub_core_grids": sc} if sc is not None else {}))
            ttnn.deallocate(t)

    comp = ttnn.ConcatMeshToTensor(mesh_device, dim=0)
    raw = {
        "meta": {
            "cases": cases,
            "pos": poss,
            "chunks": J,
            "stride": stride,
            "reps": reps,
            "chunk": CHUNK,
            "layers": list(layers),
            "n_chips": n_chips,
            "mesh_shape": mesh_shape,
            "device_ids": dev_ids,
            "head": os.popen("git rev-parse --short=11 HEAD").read().strip(),
            "text": os.environ.get("BRINGUP_POS_TOKENS", ""),
        },
        "experts": None,  # [chip][12 global expert ids] (the load's placement)
        "counts_replicated": None,
        "cells": {},
        "errors": [],
    }
    cap = {"mode": None, "layer": None, "moe": 0, "rec": None, "prof_moe": -1, "pending": None, "layer_ids": []}

    def rec_wrapped(*a, **kw):
        out = real_rec(*a, **kw)
        m = cap["mode"]
        if m is None:
            return out
        mi = cap["moe"]
        cap["moe"] += 1
        if m == "count":
            cap["layer_ids"].append(int(cap["layer"]))
            return out
        if m != "capture":
            return out
        counts = ttnn.to_torch(a[1], mesh_composer=comp).reshape(n_chips, -1).to(torch.int64)
        if raw["experts"] is None:
            ids = ttnn.to_torch(a[6], mesh_composer=comp).reshape(n_chips, -1).to(torch.int64)
            raw["experts"] = [[int(e) for e in ids[c].tolist()] for c in range(n_chips)]
        owner = {e: c for c, es in enumerate(raw["experts"]) for e in es}
        g = [int(counts[owner[e], e]) for e in range(N_EXPERTS)]
        same = bool((counts == counts[0:1]).all())
        if raw["counts_replicated"] is None:
            raw["counts_replicated"] = same
        elif not same:
            raw["counts_replicated"] = False
        cap["rec"]["g"][str(mi)] = g
        if mi == cap["prof_moe"]:
            pr = {"moe": mi, "layer": int(cap["layer"])}
            try:

                def go():
                    filler()
                    for _ in range(reps + 1):
                        real_rec(*a, **kw)

                win.run(go)
                pr["rec"] = MI._summ(win.per_chip("rec"))
                pr["ghz"] = win.ghz()
            except Exception as e:  # noqa: BLE001
                raw["errors"].append(f"{cap['rec']['key']} moe{mi} rec: {e!r}"[:400])
            cap["rec"]["prof"] = pr
            cap["pending"] = (a, kw)
        return out

    done_words = {}

    def done_for(kw, wgu):
        key = id(kw["layout"])
        if key not in done_words:
            plan = mb.flat_routed_expert_plan(
                mesh_device,
                H,
                I_DIM,
                N_EXPERTS // n_chips,
                N_EXPERTS,
                int(kw["max_tokens_per_expert"]),
                weights_bf8=wgu.dtype == ttnn.bfloat8_b,
                pin=1,
                layout=kw["layout"],
            )
            done_words[key] = (plan, mb.create_flat_routed_expert_done_words(mesh_device, plan))
        return done_words[key][1]

    def flat_call(a, kw):
        x = a[0]
        return mb.flat_routed_expert(
            x,
            a[1],
            a[2],
            a[6],
            a[7],
            a[8],
            done_for(kw, a[7]),
            I_DIM,
            int(kw["max_tokens_per_expert"]),
            activation=3,  # (clamped SiLU, limit 10: the model's, as MI.1)
            pin=1,
            token_index=a[3],
            x_pages_per_row=H // int(x.shape[-1]),
            y_row_major=True,
            down_fp32=True,
            math_fidelity=0,
            layout=kw["layout"],
        )

    def layer_wrapped(i, *a, **k):
        cap["layer"] = int(i)
        out = real_layer(i, *a, **k)
        pend, cap["pending"] = cap["pending"], None
        if pend is not None:  # the layer is done: its arena is freed, the head's buffers still its (MI.1)
            ra, rkw = pend
            outs = []
            try:

                def go():
                    filler()
                    for _ in range(reps + 1):
                        outs.append(flat_call(ra, rkw))

                win.run(go)
                cap["rec"]["prof"]["flat"] = MI._summ(win.per_chip("flat"))
            except Exception as e:  # noqa: BLE001
                raw["errors"].append(f"{cap['rec']['key']} flat: {e!r}"[:400])
            for y in outs:
                ttnn.deallocate(y)
        return out

    class RtMoE:
        """Real-time profiler records of the MoE programs only: (chip, kind, start ns, end ns)."""

        KINDS = ("moe_head", "sparse_dispatch_2d", "routed_experts_combine", "moe_tail")

        def __init__(self):
            self.rows, self.dropped, self.n = [], 0, 0

        def __call__(self, batch_):
            self.dropped += int(getattr(batch_, "dropped", 0) or 0)
            for r in batch_.records:
                self.n += 1
                f = float(r.frequency)
                if f <= 0 or r.end_timestamp <= r.start_timestamp:
                    continue
                src = " ".join(str(s).replace("\\", "/") for s in r.kernel_sources)
                kind = next((k for k in self.KINDS if f"/{k}/" in src), None)
                if kind is None:
                    continue
                self.rows.append(
                    (d2c.get(int(r.chip_id), int(r.chip_id)), kind, r.start_timestamp / f, r.end_timestamp / f)
                )

        def per_layer(self) -> dict:
            """{kind: [[us of chip c in MoE layer i] for i]} (each chip's records of a kind in start order)."""
            by = {}
            for c, k, s, e in self.rows:
                by.setdefault(k, {}).setdefault(c, []).append((s, e))
            out = {}
            for k, chips in by.items():
                n = min(len(v) for v in chips.values())
                rows = []
                for i in range(n):
                    rows.append(
                        [round((sorted(chips[c])[i][1] - sorted(chips[c])[i][0]) / 1e3, 2) for c in range(n_chips)]
                    )
                out[k] = rows
            return out

    def run_chunk(cell, j):
        case, h = cell["case"], cell["h"]
        L = lanes(case, j, J)
        n = len(L)
        segs, lane_ids, sts = [], [], []
        for q in range(n):  # (the lanes' order rotates every chunk, as the ladder's harness)
            r, off, ln = L[(q + j) % n]
            s = h + off
            segs.append(Segment(r, s, s + ln, None))
            t0 = r * stride + off
            lane_ids.append(text[t0 : t0 + ln].long())
            sts.append(states[r])
        desc = ChunkDescriptor.packed(CHUNK, segs) if case == "4x2k" else GluedChunk(CHUNK, tuple(segs))
        inp = PD.make_input(mesh_device, desc, lane_ids)
        model.sync()
        try:
            ids = PD.ids_from_input(mesh_device, inp, desc)
            PD.run_chunk(model, desc, ids, sts, layers, last=False, inp=inp)
            model.sync()
        finally:
            ttnn.deallocate(inp)

    monkeypatch.setattr(mb, "routed_experts_combine", rec_wrapped)
    had_layer = model.__dict__.get("layer")
    model.layer = layer_wrapped
    t_all = time.time()
    n_moe = None
    try:
        with _pc.packed("on"), _pc.switch("PACKED_GLUED", "on"):
            ci = 0
            for h in poss:
                for case in cases:
                    key = f"{case}|{h}"
                    cell = {"case": case, "h": h}
                    t_cell = time.time()
                    cap["mode"], cap["moe"], cap["layer_ids"] = "count", 0, []
                    run_chunk(cell, 0)  # (warm: the cell's programs built; the MoE layers counted)
                    if n_moe is None:
                        n_moe = cap["moe"]
                        raw["meta"]["moe_layers"] = list(cap["layer_ids"])
                    cap["mode"] = None
                    chunks = []
                    rt_js = sorted({J - 1 - 2 * q for q in range(n_rt)}) if n_rt else []
                    for j in range(J):
                        rec = {"key": key, "j": j, "lanes": lanes(case, j, J), "train": is_train(case, j, J), "g": {}}
                        cap["rec"], cap["moe"] = rec, 0
                        cap["prof_moe"] = (j + 4 * ci) % n_moe if prof_on else -1
                        cap["mode"] = "capture"
                        try:
                            run_chunk(cell, j)
                        finally:
                            cap["mode"], cap["pending"] = None, None
                        if j in rt_js:  # the same chunk again, no reads, MoE programs under the real-time profiler
                            rt = RtMoE()
                            hrt = ttnn.device.RegisterProgramRealtimeProfilerCallback(rt)
                            try:
                                run_chunk(cell, j)
                                ttnn.synchronize_device(mesh_device)
                                t_end, last_n, t_last = time.monotonic() + 3.0, -1, time.monotonic()
                                while time.monotonic() < t_end:
                                    if rt.n != last_n:
                                        last_n, t_last = rt.n, time.monotonic()
                                    elif time.monotonic() - t_last >= 0.2:
                                        break
                                    time.sleep(0.01)
                            finally:
                                ttnn.device.UnregisterProgramRealtimeProfilerCallback(hrt)
                            if rt.dropped:
                                raw["errors"].append(f"{key} j{j} rt: {rt.dropped} records dropped")
                            rec["rt"] = rt.per_layer()
                        chunks.append(rec)
                    raw["cells"][key] = {
                        "case": case,
                        "h": h,
                        "chunks": chunks,
                        "seconds": round(time.time() - t_cell, 1),
                    }
                    q = quick(raw, key)
                    print(f"MB1 {key}: {q} ({time.time() - t_cell:.0f} s)", flush=True)
                    ci += 1
    finally:
        cap["mode"] = None
        if had_layer is not None:
            model.layer = had_layer
        else:
            try:
                del model.layer
            except AttributeError:
                pass
        model.state = saved_state
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        ttnn.deallocate(fill_src)
    raw["meta"]["seconds"] = round(time.time() - t_all, 1)
    for e in raw["errors"]:
        print(f"MB1 error: {e}", flush=True)

    blob = gzip.compress(json.dumps(raw).encode())
    target = metrics.results_dir() / f"{metrics.record_task()}_probe_raw.json.gz"
    if len(blob) >= 500_000:
        target = os.environ.get("MB1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/mb1/mb1_raw.json.gz"
    os.makedirs(os.path.dirname(str(target)), exist_ok=True)
    with open(target, "wb") as f:
        f.write(blob)
    print(f"MB1 raw -> {target} ({len(blob) / 1e3:.0f} KB), {raw['meta']['seconds']} s", flush=True)
    summary = analyse(raw)
    summary["raw"] = str(target)
    for line in report_lines(summary):
        print(line, flush=True)
    metrics.record_json("probe", summary)
    for key, c in summary["cells"].items():
        tag = key.replace("|", "_h")
        metrics.record(f"mb1_{tag}_chip_tiles_max_over_mean", c["chip_tiles_max_over_mean"]["median"])
        metrics.record(f"mb1_{tag}_ideal_saving_ms", c["ideal_saving_ms"]["median"])
    metrics.record("mb1_errors", len(raw["errors"]))
    assert raw["cells"] and all(len(c["chunks"]) == J for c in raw["cells"].values())
    assert all(len(ch["g"]) == n_moe for c in raw["cells"].values() for ch in c["chunks"]), "a MoE layer not captured"
    for c in raw["cells"].values():
        for ch in c["chunks"]:
            for g in ch["g"].values():
                assert sum(g) == CHUNK * TOPK, f"routed rows {sum(g)} != {CHUNK * TOPK}"


# ------------------------------------------------------------------------------------------------- offline analysis
def _np():
    import numpy as np

    return np


def chip_matrix(raw):
    """[n_chips, 384] 0/1: expert e on chip c (the load's placement)."""
    np = _np()
    n = raw["meta"]["n_chips"]
    M = np.zeros((n, N_EXPERTS))
    for c, es in enumerate(raw["experts"]):
        M[c, es] = 1
    return M


def chip_stats(g, M):
    """g [..., 384] rows an expert -> (rows, tiles, active) [..., chips] for placement matrix M [chips, 384]."""
    np = _np()
    g = np.asarray(g, dtype=float)
    tiles = np.ceil(g / TILE)
    return g @ M.T, tiles @ M.T, (g > 0).astype(float) @ M.T


class Cost:
    """Per-chip flat-alone us = c0 + a x active experts + b x row tiles (fit); the fused call = the slowest chip's +
    the combine's exposed tail."""

    def __init__(self, fit=MI1_FIT, tail=MI1_COMBINE_EXPOSED_US):
        self.c0, self.a, self.b = fit[:3]
        self.tail = tail

    def chip(self, active, tiles):
        return self.c0 + self.a * active + self.b * tiles

    def call(self, active, tiles):
        """the fused call's us of a layer from per-chip active / tiles arrays [..., chips]: slowest chip + tail."""
        return self.chip(active, tiles).max(axis=-1) + self.tail

    def balanced(self, g):
        """the call's us with the same experts' tiles spread evenly over the chips (no expert split): every chip at the
        mean tiles and mean active experts."""
        np = _np()
        g = np.asarray(g, dtype=float)
        tiles = np.ceil(g / TILE).sum(axis=-1)
        act = (g > 0).sum(axis=-1)
        return self.chip(act / 32.0, np.ceil(tiles / 32.0)) + self.tail


def _q(xs):
    np = _np()
    xs = np.asarray(xs, dtype=float).ravel()
    if not len(xs):
        return {}
    return {
        "median": round(float(np.median(xs)), 3),
        "p10": round(float(np.percentile(xs, 10)), 3),
        "p90": round(float(np.percentile(xs, 90)), 3),
        "min": round(float(xs.min()), 3),
        "max": round(float(xs.max()), 3),
        "mean": round(float(xs.mean()), 3),
    }


def _cells(raw):
    """{key: (G [chunks, layers, 384], train mask [chunks], chunks)}"""
    np = _np()
    out = {}
    for key, c in raw["cells"].items():
        ch = c["chunks"]
        nl = len(ch[0]["g"])
        G = np.array([[ch_["g"][str(i)] for i in range(nl)] for ch_ in ch], dtype=float)
        out[key] = (G, np.array([bool(x["train"]) for x in ch]), ch)
    return out


def fit_cost(raw):
    """Refit the per-chip model on the profiled layers' flat-alone records (every cell): (c0, a, b, r2, n), and the
    combine's exposed tail (rec - flat slowest chip, median us)."""
    np = _np()
    M = chip_matrix(raw)
    pts, tails, maxpred = [], [], []
    for key, c in raw["cells"].items():
        for ch in c["chunks"]:
            pr = ch.get("prof") or {}
            flat = pr.get("flat") or {}
            if not flat.get("chips"):
                continue
            g = ch["g"][str(pr["moe"])]
            _, t, a = chip_stats(g, M)
            for cc, us in flat["chips"].items():
                pts.append((a[int(cc)], t[int(cc)], us))
            if (pr.get("rec") or {}).get("max"):
                tails.append(pr["rec"]["max"] - flat["max"])
            maxpred.append((flat["max"], a, t))
    if len(pts) < 8:
        return None
    X = np.array([[1.0, p[0], p[1]] for p in pts])
    y = np.array([p[2] for p in pts])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - float(((y - pred) ** 2).sum()) / (float(((y - y.mean()) ** 2).sum()) or 1.0)
    cost = Cost(tuple(coef), _med(tails) if tails else MI1_COMBINE_EXPOSED_US)
    err = [cost.chip(a, t).max() - fm for fm, a, t in maxpred]
    return {
        "c0": round(float(coef[0]), 2),
        "a_active": round(float(coef[1]), 2),
        "b_tile": round(float(coef[2]), 3),
        "r2": round(r2, 3),
        "n_points": len(pts),
        "n_layers": len(maxpred),
        "tail_us": round(cost.tail, 1),
        "tail_q": _q(tails),
        "slowest_chip_pred_minus_meas_us": _q(err),
    }


# ---- options (evaluated on the test half; tables learned on the train half)
def place_static(train_G, n_chips=32, per=12, iters=4000, seed=0):
    """A placement [n_chips, 384] learned on train chunks' counts [n, 384] (one layer): LPT on the mean tiles, then
    swaps that lower the train chunks' mean slowest-chip tiles + active (the cost model's weights are applied by the
    caller through tiles; here tiles only, plus a tie-break on rows)."""
    np = _np()
    T = np.ceil(np.asarray(train_G, dtype=float) / TILE)  # [n, 384]
    mu = T.mean(axis=0)
    order = np.argsort(-mu, kind="stable")
    owner = np.zeros(N_EXPERTS, dtype=int)
    load = np.zeros(n_chips)
    slots = np.zeros(n_chips, dtype=int)
    for e in order:
        c = min((c for c in range(n_chips) if slots[c] < per), key=lambda c: load[c])
        owner[e] = c
        load[c] += mu[e]
        slots[c] += 1
    rng = random.Random(seed)

    def obj(own):
        C = np.zeros((T.shape[0], n_chips))
        for c in range(n_chips):
            C[:, c] = T[:, own == c].sum(axis=1)
        return C.max(axis=1).mean(), C

    best, C = obj(owner)
    for _ in range(iters):
        # swap an expert of a chip that is the slowest in some chunk with one of another chip
        hot = int(np.argmax((C == C.max(axis=1, keepdims=True)).sum(axis=0) + C.mean(axis=0) * 1e-6))
        ea = rng.choice(list(np.where(owner == hot)[0]))
        eb = rng.randrange(N_EXPERTS)
        if owner[eb] == hot:
            continue
        cb = owner[eb]
        C2 = C.copy()
        C2[:, hot] += T[:, eb] - T[:, ea]
        C2[:, cb] += T[:, ea] - T[:, eb]
        v = C2.max(axis=1).mean()
        if v < best - 1e-9:
            owner[ea], owner[eb] = cb, hot
            best, C = v, C2
    M = np.zeros((n_chips, N_EXPERTS))
    M[owner, np.arange(N_EXPERTS)] = 1
    return M


def replica_eval(G, M, hot, cost, n_chips=32):
    """The call's us for counts G [n, 384] with replicas: hot = [(expert, extra chip)]; a replicated expert's rows split
    evenly between its home and its extra chip (P.46's rule); the extra chip streams one more expert when it gets rows.
    """
    np = _np()
    G = np.asarray(G, dtype=float)
    rows, tiles, act = chip_stats(G, M)
    owner = M.argmax(axis=0)
    for e, c2 in hot:
        c1 = owner[e]
        r = G[:, e]
        half_hi = np.ceil(r / 2)
        half_lo = r - half_hi
        t_full = np.ceil(r / TILE)
        tiles[:, c1] += np.ceil(half_hi / TILE) - t_full
        tiles[:, c2] += np.ceil(half_lo / TILE)
        act[:, c1] -= ((r > 0) & (half_hi == 0)).astype(float)
        act[:, c2] += (half_lo > 0).astype(float)
    return cost.call(act, tiles)


def replica_table(G_train, M, n_rep=32, n_chips=32):
    """[(expert, extra chip)]: the n_rep experts with the most mean rows, each onto the chip with the least mean tiles
    (one extra slot a chip, never its own home chip)."""
    np = _np()
    G_train = np.asarray(G_train, dtype=float)
    if G_train.ndim == 1:
        G_train = G_train[None]
    mu = G_train.mean(axis=0)
    _, tiles, _ = chip_stats(G_train, M)
    load = tiles.mean(axis=0).astype(float)
    owner = M.argmax(axis=0)
    used = set()
    out = []
    for e in np.argsort(-mu, kind="stable")[:n_rep]:
        cands = [c for c in range(n_chips) if c not in used and c != owner[e]]
        if not cands:
            break
        c2 = min(cands, key=lambda c: load[c])
        used.add(c2)
        moved = math.ceil(mu[e] / 2 / TILE)
        load[c2] += moved
        load[owner[e]] -= moved
        out.append((int(e), int(c2)))
    return out


def capacity_eval(G, M, cost, factor):
    """Upper bound of a capacity-aware dispatch: every chip's rows capped at factor x the mean chip's (the overflow
    computed elsewhere at no cost, or dropped: an accuracy change)."""
    np = _np()
    rows, tiles, act = chip_stats(G, M)
    capt = np.ceil(factor * rows.sum(axis=-1, keepdims=True) / rows.shape[-1] / TILE)
    return cost.call(act, np.minimum(tiles, capt + act))


def analyse(raw: dict) -> dict:
    """The report's numbers from a raw record (pure Python + numpy, no device)."""
    np = _np()
    M = chip_matrix(raw)
    n_chips = raw["meta"]["n_chips"]
    ms = raw["meta"].get("mesh_shape", [8, 4])
    cols = ms[1]
    fit = fit_cost(raw)
    use_fit = bool(fit) and fit["r2"] >= 0.8 and fit["b_tile"] > 0  # (else MI.1's fit: 640 chip-layers, R^2 0.907)
    cost = Cost((fit["c0"], fit["a_active"], fit["b_tile"]), fit["tail_us"]) if use_fit else Cost()
    cells = _cells(raw)
    out = {"meta": raw["meta"], "fit": fit, "cost_model": "refit" if use_fit else "MI.1", "counts_replicated": raw.get("counts_replicated"), "cells": {},
           "layers": {}, "options": {}, "rt": {}, "prof": {}, "errors": raw.get("errors", [])}  # fmt: skip
    colM = np.zeros((cols, n_chips))
    for c in range(n_chips):
        colM[c % cols, c] = 1
    for key, (G, tr, ch) in cells.items():
        rows, tiles, act = chip_stats(G, M)  # [chunks, layers, chips]
        crow = rows @ colM.T
        ex_mean = G.sum(axis=-1, keepdims=True) / N_EXPERTS
        call = cost.call(act, tiles)  # [chunks, layers]
        bal = cost.balanced(G)
        med_chip = cost.chip(act, tiles)
        out["cells"][key] = {
            "chunks": int(G.shape[0]),
            "moe_layers": int(G.shape[1]),
            "chip_rows_max_over_mean": _q(rows.max(-1) / rows.mean(-1)),
            "chip_tiles_max_over_mean": _q(tiles.max(-1) / tiles.mean(-1)),
            "chip_tiles_max": _q(tiles.max(-1)),
            "chip_tiles_mean": round(float(tiles.mean()), 2),
            "chip_active_mean": round(float(act.mean()), 2),
            "chip_active_min": _q(act.min(-1)),
            "column_rows_max_over_mean": _q(crow.max(-1) / crow.mean(-1)),
            "expert_max_over_mean": _q(G.max(-1) / ex_mean[..., 0]),
            "expert_max_rows": _q(G.max(-1)),
            "experts_idle": _q((G == 0).sum(-1)),
            "tiles_max_sum_chunk": _q(tiles.max(-1).sum(-1)),
            "tiles_balanced_sum_chunk": _q(np.ceil(np.ceil(G / TILE).sum(-1) / n_chips).sum(-1)),
            "call_ms_chunk_model": _q(call.sum(-1) / 1e3),
            "balanced_ms_chunk_model": _q(bal.sum(-1) / 1e3),
            "ideal_saving_ms": _q((call - bal).sum(-1) / 1e3),
            "median_chip_ms_chunk_model": _q(np.median(med_chip, axis=-1).sum(-1) / 1e3),
            "chunk_spread_of_tiles_max_over_mean": _q(
                np.std(tiles.max(-1) / tiles.mean(-1), axis=0)
            ),  # (std over chunks, per layer)
        }
        # per layer (median over chunks)
        out["layers"][key] = [
            {
                "moe": li,
                "tiles_max_over_mean": round(float(np.median(tiles[:, li].max(-1) / tiles[:, li].mean(-1))), 3),
                "tiles_max_over_mean_p90": round(
                    float(np.percentile(tiles[:, li].max(-1) / tiles[:, li].mean(-1), 90)), 3
                ),
                "expert_max_rows": int(np.median(G[:, li].max(-1))),
                "saving_us": round(float(np.median(call[:, li] - bal[:, li])), 1),
            }
            for li in range(G.shape[1])
        ]
        # the profiled layers (measured, not modelled)
        pr = [c_.get("prof") for c_ in ch if (c_.get("prof") or {}).get("flat")]
        if pr:
            out["prof"][key] = {
                "n": len(pr),
                "flat_max_minus_med_us": _q([p["flat"]["max"] - p["flat"]["med"] for p in pr]),
                "flat_max_over_med": _q([p["flat"]["max"] / max(p["flat"]["med"], 1) for p in pr]),
                "flat_max_us": _q([p["flat"]["max"] for p in pr]),
                "flat_med_us": _q([p["flat"]["med"] for p in pr]),
                "rec_us": _q([p["rec"]["max"] for p in pr if (p.get("rec") or {}).get("max")]),
            }
        # in-chunk (rt pass): slowest vs mean chip per kind, summed over layers; dispatch vs received rows
        rts = [(c_["rt"], G[i]) for i, c_ in enumerate(ch) if c_.get("rt")]
        if rts:
            agg = {}
            xs, ys = [], []
            for rt, Gc in rts:
                r_, _, _ = chip_stats(Gc, M)
                for kind, lay in rt.items():
                    A = np.array(lay)  # [layers, chips]
                    a = agg.setdefault(kind, {"max": [], "mean": [], "min": []})
                    a["max"].append(A.max(-1).sum() / 1e3)
                    a["mean"].append(A.mean(-1).sum() / 1e3)
                    a["min"].append(A.min(-1).sum() / 1e3)
                    if kind == "sparse_dispatch_2d" and A.shape[0] == r_.shape[0]:
                        for li in range(A.shape[0]):
                            xs += list(r_[li])
                            ys += list(A[li])
            res = {k: {s: round(_med(v[s]), 3) for s in v} for k, v in agg.items()}
            if len(xs) > 8:
                X = np.array([[1.0, x] for x in xs])
                coef, *_ = np.linalg.lstsq(X, np.array(ys), rcond=None)
                cc = float(np.corrcoef(xs, ys)[0, 1])
                res["dispatch_vs_rows"] = {
                    "us0": round(float(coef[0]), 1),
                    "us_per_krow": round(float(coef[1]) * 1e3, 2),
                    "corr": round(cc, 3),
                }
            out["rt"][key] = res
    # ---- options: tables from the train halves of the 131072 cells (pooled over packings), scored on test halves
    keys = list(cells)
    trk = [k for k in keys if k.endswith("|131072")] or keys
    nl = cells[keys[0]][0].shape[1]
    Gtr = np.concatenate([cells[k][0][cells[k][1]] for k in trk], axis=0)  # [n, layers, 384]
    Ms = [place_static(Gtr[:, li]) for li in range(nl)]
    Ms_freq = [place_static(Gtr[:, li], iters=0) for li in range(nl)]  # (frequency only: LPT on the mean tiles)
    Gall = np.concatenate([cells[k][0] for k in trk], axis=0)
    Ms_all = [place_static(Gall[:, li]) for li in range(nl)]  # (every 131072 chunk: the test tokens in-sample)
    reps = [replica_table(Gtr[:, li], M, 32) for li in range(nl)]
    reps_place = [replica_table(Gtr[:, li], Ms[li], 32) for li in range(nl)]
    for key, (G, tr, ch) in cells.items():
        te = ~tr
        Gt = G[te]
        _, t0, a0 = chip_stats(Gt, M)
        base = cost.call(a0, t0).sum(-1)
        bal = cost.balanced(Gt).sum(-1)
        res = {"n_test": int(te.sum()), "base_ms": _q(base / 1e3), "ideal_ms": _q((base - bal) / 1e3)}
        sp = np.zeros_like(base)
        spf = np.zeros_like(base)
        spa = np.zeros_like(base)
        spo = np.zeros_like(base)
        hot = np.zeros_like(base)
        rp = np.zeros_like(base)
        rpp = np.zeros_like(base)
        orc = np.zeros_like(base)
        prev = np.zeros_like(base)
        for li in range(nl):
            _, t1, a1 = chip_stats(Gt[:, li], Ms[li])
            sp += cost.call(a1, t1)
            _, t1, a1 = chip_stats(Gt[:, li], Ms_freq[li])
            spf += cost.call(a1, t1)
            _, t1, a1 = chip_stats(Gt[:, li], Ms_all[li])
            spa += cost.call(a1, t1)
            T = np.ceil(
                Gt[:, li] / TILE
            )  # the indivisible floor: no chip below the mean, none below the hottest expert
            floor = np.maximum(np.ceil(T.sum(-1) / n_chips), T.max(-1))
            hot += cost.chip(a0[:, li].mean(-1), floor) + cost.tail
            rp += replica_eval(Gt[:, li], M, reps[li], cost)
            rpp += replica_eval(Gt[:, li], Ms[li], reps_place[li], cost)
            for n_i, i in enumerate(np.where(te)[0]):  # oracle: the chunk's own counts; previous: the chunk before
                Mo = place_static(G[i, li][None], iters=1500)
                _, to, ao = chip_stats(G[i, li][None], Mo)
                spo[n_i] += cost.call(ao, to)[0]
                orc[n_i] += replica_eval(G[i, li][None], M, replica_table(G[i, li], M, 32), cost)[0]
                if i > 0:
                    prev[n_i] += replica_eval(G[i, li][None], M, replica_table(G[i - 1, li], M, 32), cost)[0]
                else:  # (no chunk before: no replicas)
                    _, ti, ai = chip_stats(G[i, li][None], M)
                    prev[n_i] += cost.call(ai, ti)[0]
        remap = HEAD_REMAP_US * nl
        res["static_placement_ms"] = _q((base - sp) / 1e3)
        res["static_placement_freq_only_ms"] = _q((base - spf) / 1e3)
        res["static_placement_in_sample_ms"] = _q((base - spa) / 1e3)
        res["placement_oracle_ms"] = _q((base - spo) / 1e3)
        res["hot_expert_floor_ms"] = _q((base - hot) / 1e3)
        res["replicas32_static_ms"] = _q((base - rp) / 1e3)
        res["replicas32_static_net_ms"] = _q((base - rp - remap) / 1e3)
        res["placement_plus_replicas32_ms"] = _q((base - rpp) / 1e3)
        res["placement_plus_replicas32_net_ms"] = _q((base - rpp - remap) / 1e3)
        res["replicas32_prev_chunk_ms"] = _q((base - prev) / 1e3)
        res["replicas32_oracle_ms"] = _q((base - orc) / 1e3)
        for f in (1.25, 1.5):
            cp = sum(capacity_eval(Gt[:, li], M, cost, f) for li in range(nl))
            res[f"capacity_{f}_upper_ms"] = _q((base - cp) / 1e3)
        out["options"][key] = res
    # ---- across sessions: tables from 1x8k|131072's chunks of regions 0-3 (j < J/2), scored on the chunks that hold only
    # regions 4-7 (1x8k / 4x2k, j >= J/2): other agentic sessions than the tables saw (DS41-302: hot experts follow the text)
    out["cross_session"] = {}
    src = "1x8k|131072"
    if src in cells:
        G0 = cells[src][0]
        half = G0.shape[0] // 2
        Mx = [place_static(G0[:half, li]) for li in range(nl)]
        Rx = [replica_table(G0[:half, li], M, 32) for li in range(nl)]
        for key, (G, tr, ch) in cells.items():
            if not key.startswith(("1x8k", "4x2k")):
                continue
            Gt = G[G.shape[0] // 2 :]
            _, t0, a0 = chip_stats(Gt, M)
            base = cost.call(a0, t0).sum(-1)
            sp = sum(cost.call(*chip_stats(Gt[:, li], Mx[li])[2:0:-1]) for li in range(nl))
            rp = sum(replica_eval(Gt[:, li], M, Rx[li], cost) for li in range(nl))
            out["cross_session"][key] = {
                "n_test": int(Gt.shape[0]),
                "base_ms": _q(base / 1e3),
                "ideal_ms": _q((base - cost.balanced(Gt).sum(-1)) / 1e3),
                "static_placement_ms": _q((base - sp) / 1e3),
                "replicas32_static_ms": _q((base - rp) / 1e3),
                "replicas32_static_net_ms": _q((base - rp - HEAD_REMAP_US * nl) / 1e3),
            }
    # ---- skew: the hottest experts' share of the rows, and how stable the hot set is
    out["skew"] = {}
    for key, (G, tr, ch) in cells.items():
        srt = -np.sort(-G, axis=-1)
        tot = G.sum(-1)
        hot8 = [[set(np.argsort(-G[i, li], kind="stable")[:8].tolist()) for li in range(nl)] for i in range(G.shape[0])]
        ov = [len(hot8[i][li] & hot8[i + 1][li]) / 8 for i in range(G.shape[0] - 1) for li in range(nl)]
        out["skew"][key] = {
            "top1_share": _q(srt[..., 0] / tot),
            "top8_share": _q(srt[..., :8].sum(-1) / tot),
            "top32_share": _q(srt[..., :32].sum(-1) / tot),
            "hot8_overlap_consecutive": _q(ov),
        }
    if src in cells:  # hot-8 overlap between sessions: 1x8k chunks of different regions
        G0, ch0 = cells[src][0], cells[src][2]
        reg = [c_["lanes"][0][0] for c_ in ch0]
        ov = []
        for i in range(G0.shape[0]):
            for k in range(i + 1, G0.shape[0]):
                if reg[i] != reg[k]:
                    for li in range(nl):
                        a = set(np.argsort(-G0[i, li], kind="stable")[:8].tolist())
                        b = set(np.argsort(-G0[k, li], kind="stable")[:8].tolist())
                        ov.append(len(a & b) / 8)
        out["skew"]["hot8_overlap_between_sessions_1x8k_131072"] = _q(ov)
    return out


def quick(raw, key) -> str:
    np = _np()
    M = chip_matrix(raw)
    c = raw["cells"][key]
    G = np.array([[ch["g"][str(i)] for i in range(len(ch["g"]))] for ch in c["chunks"]], dtype=float)
    rows, tiles, act = chip_stats(G, M)
    r = tiles.max(-1) / tiles.mean(-1)
    cost = Cost()
    sav = (cost.call(act, tiles) - cost.balanced(G)).sum(-1) / 1e3
    pr = [ch["prof"] for ch in c["chunks"] if (ch.get("prof") or {}).get("flat")]
    fm = _med([p["flat"]["max"] - p["flat"]["med"] for p in pr])
    return (
        f"chip tiles max/mean median {np.median(r):.2f} (p90 {np.percentile(r, 90):.2f}); tiles max sum a chunk "
        f"{np.median(tiles.max(-1).sum(-1)):.0f} vs mean {np.median(tiles.mean(-1).sum(-1)):.0f}; ideal saving "
        f"(MI.1 fit) {np.median(sav):.2f} ms; profiled layers flat slowest - median chip {fm:.0f} us (n {len(pr)})"
    )


def report_lines(sm: dict) -> list:
    out = [f"MB1 fit: {sm['fit']}", f"MB1 counts replicated on every chip: {sm['counts_replicated']}"]
    for k, v in sm["cells"].items():
        out.append(f"MB1 cell {k}: {v}")
    for k, v in sm["prof"].items():
        out.append(f"MB1 prof {k}: {v}")
    for k, v in sm["rt"].items():
        out.append(f"MB1 rt {k}: {v}")
    for k, v in sm["options"].items():
        out.append(f"MB1 options {k}: {v}")
    for k, v in sm.get("cross_session", {}).items():
        out.append(f"MB1 cross-session {k}: {v}")
    for k, v in sm.get("skew", {}).items():
        out.append(f"MB1 skew {k}: {v}")
    return out
