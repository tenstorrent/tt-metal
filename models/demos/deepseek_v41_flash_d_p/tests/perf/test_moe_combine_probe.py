# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MI.1 (OWNER 2026-12-15, investigation only, no model / fork change): where ttnn.bringup.ds41.moe_block's
routed_experts_combine (the flat routed experts + the L1-accumulating combine, one program a chip) spends its ~0.94 ms
a layer on a 4x2k steady chunk, its roofline and its load balance.

The op has no device-side stamps of its own (no DeviceZoneScoped / timestamp in the flat expert's or the combine's
kernels), and the device profiler's per-kernel mode needs TT_METAL_DEVICE_PROFILER=1 at the mesh open (the resident
runner refuses it, core/batch.py; IZ.1 opened a mesh of its own for it, which this task's one-load rule forbids). So
the call is taken apart with the real-time profiler (per program, per chip: start / end) on the held model, by running
the op's own halves on the layer's real inputs, inside the chunk, right where the model runs them:

- ``rec``: routed_experts_combine again on the same inputs (dispatched rows, counts, regions, token index, the head's
  table / plan, the block's arena), MI1_REPS times back to back behind a filler of eltwise work (DS41-248: a lone
  program's time includes the host-dispatch skew at its start barrier). Bit-identical outputs (the int32 snap), so the
  chunk is unchanged. Per chip: the program's time; every chip ends together (the combine's barrier and the rows from
  every chip), so this is the slowest chip's time.
- ``flat``: the flat routed expert ALONE (ttnn.bringup.ds41.moe_block.flat_routed_expert: the same plan, weights,
  fidelity, activation and fp32 down accumulation as the fused op's flat half; y row-major to DRAM instead of the L1
  hand-off to the combine) on the same dispatched rows / counts / regions / token index, after the layer (the block's
  arena freed). No cross-chip coupling: each chip's time is its OWN expert work (the load balance).
- ``syn``: the flat expert alone on synthetic counts over the same rows (MI1_SYN_LAYER's weights): every chip the same
  routing - no expert active (the fixed cost), all 12 local experts at n row tiles (the weight stream with 12 active),
  one expert at n row tiles (the FPU slope a tile).
- the layer's routing: per chip its 12 local experts' row counts (head.counts, read back in the test only).

The chunk itself (in-chunk per-chip program times of moe_head / sparse_dispatch_2d / routed_experts_combine / moe_tail)
is WD.6's record of the same cell, text and MoE code (/scratch/dnijemcevic/wd6/wd6.json.gz; never re-measured).

One load (the serving runtime's slots as test_wd1_chunk_time; layers 0-20 under DECODER_SKIP=decode, the gate's
packed env). Cell: MI1_CASE (4x2k) x MI1_POS (131072), steady, after its real previous chunk.

    BRINGUP_CHUNK=8192 <the gate's packed env> DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_moe_combine_probe.py

Writes results/MI.1_probe.json (summary + per-layer tables) and the raw record results/MI.1_probe_raw.json.gz when it is
under 500 KB (else MI1_OUT / /scratch/$USER/mi1/mi1_raw.json.gz, its path in the summary). ``analyse(raw)`` is pure
Python (no device): the tables of results/MI.1_report.md.
"""

from __future__ import annotations

import gzip
import importlib
import json
import os
import statistics
import time

import pytest

H, I_DIM, N_EXPERTS, TOPK = 5120, 2304, 384, 6
BFP4_TILE_BYTES = 576  # (bfloat4_b: 1024 x 4 bits + 64 exponent bytes)
EXPERT_BYTES = 3 * H * I_DIM * BFP4_TILE_BYTES // 1024  # (w1 / w3 / w2 of one expert: 19.9 MB)
ROW_FLOP = 2 * 3 * H * I_DIM  # (one routed row through w1, w3, w2)
LOFI_FLOP_CYCLE = 4096  # (a Tensix core's matmul at LoFi, FLOP a cycle; DS41-299)
DRAM_GBS = 512.0  # (Blackhole's GDDR6 peak a chip, the DS41 roofline's figure)
GATE_UP_CORES, DOWN_CORES = 48, 32  # (the flat plan on the 8x4: tests/test_p17_moe_plan.py)
OPS = ("moe_head", "sparse_dispatch_2d", "routed_experts_combine", "moe_tail")
WD6 = "/scratch/dnijemcevic/wd6/wd6.json.gz"

BATCH_SHARED = True
BATCH_ITEM_VARS = ("MI1_POS", "MI1_CASE", "MI1_REPS", "MI1_SYN_LAYER", "MI1_SYN", "MI1_OUT", "MI1_WARM")
BATCH_POS_VARS = ("MI1_POS",)
BATCH_LAYERS = "executed"


def _med(xs):
    return statistics.median(xs) if xs else 0.0


# ---------------------------------------------------------------------------------------------------- device helpers
class _Window:
    """Every program record (runtime id, chip, kind, start ns, end ns, GHz) of the work ``fn`` enqueues."""

    def __init__(self, mesh, dev_to_chip):
        self.mesh, self.d2c, self.rows, self.dropped = mesh, dev_to_chip, [], 0

    def _cb(self, batch_):
        self.dropped += int(getattr(batch_, "dropped", 0) or 0)
        for r in batch_.records:
            f = float(r.frequency)
            if f <= 0 or r.end_timestamp <= r.start_timestamp:
                continue
            src = [str(s).replace("\\", "/") for s in r.kernel_sources]
            kind = (
                "rec"
                if any("routed_experts_combine" in s for s in src)
                else "flat"
                if any("flat_routed_expert" in s for s in src)
                else "other"
            )
            c = self.d2c.get(int(r.chip_id), int(r.chip_id))
            self.rows.append((int(r.runtime_id), c, kind, r.start_timestamp / f, r.end_timestamp / f, f))

    def run(self, fn, settle_s: float = 0.15, timeout_s: float = 3.0):
        import ttnn

        self.rows, self.dropped = [], 0
        h = ttnn.device.RegisterProgramRealtimeProfilerCallback(self._cb)
        try:
            out = fn()
            ttnn.synchronize_device(self.mesh)
            t_end, n, t_last = time.monotonic() + timeout_s, -1, time.monotonic()
            while time.monotonic() < t_end:
                if len(self.rows) != n:
                    n, t_last = len(self.rows), time.monotonic()
                elif n and time.monotonic() - t_last >= settle_s:
                    break
                time.sleep(0.01)
        finally:
            ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
        assert not self.dropped, f"the real-time profiler dropped {self.dropped} records"
        return out

    def per_chip(self, kind: str, skip_first: bool = True) -> dict:
        """{chip: [us of each call of ``kind`` in launch order]} (the first call dropped: its start skew)."""
        by = {}
        for rid, c, k, s, e, f in self.rows:
            if k == kind:
                by.setdefault(c, []).append((s, e))
        out = {}
        for c, v in by.items():
            v.sort()
            us = [round((e - s) / 1e3, 2) for s, e in v]
            out[c] = us[1:] if skip_first and len(us) > 1 else us
        return out

    def ghz(self) -> float:
        fs = [r[5] for r in self.rows]
        return round(_med(fs), 4) if fs else 0.0


def _summ(per_chip: dict) -> dict:
    """per chip median us, and the max / min / median chip."""
    m = {int(c): round(_med(v), 2) for c, v in per_chip.items() if v}
    if not m:
        return {"chips": {}, "max": 0.0, "min": 0.0, "med": 0.0, "argmax": -1}
    return {
        "chips": m,
        "max": max(m.values()),
        "min": min(m.values()),
        "med": round(_med(list(m.values())), 2),
        "argmax": max(m, key=m.get),
    }


# ------------------------------------------------------------------------------------------------------- the test
@pytest.mark.timeout(3 * 3600)
def test_moe_combine_probe(mesh_device, monkeypatch):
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
    from models.demos.deepseek_v41_flash_d_p.tt.cores import sub_cores
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    _pc = importlib.reload(_pc)
    WD = importlib.reload(importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_wd1_chunk_time"))
    S = spec()
    CHUNK = _pc.CHUNK
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "run with DS41_DECODER_SKIP=decode (the serving path's mode)"
    from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler

    require_realtime_profiler("MI.1's program times")

    case = os.environ.get("MI1_CASE", "4x2k")
    h = int(os.environ.get("MI1_POS", "131072"))
    reps = int(os.environ.get("MI1_REPS", "4"))
    n_warm = int(os.environ.get("MI1_WARM", "2"))
    syn_layer = int(os.environ.get("MI1_SYN_LAYER", "3"))
    syn_on = os.environ.get("MI1_SYN", "1") != "0"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(4))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    saved_state = model.state
    text = PositionGolden(S, 3 * WD.SHIFT + h + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)

    dev_ids = [int(d) for d in mesh_device.get_device_ids()]
    d2c = {d: c for c, d in enumerate(dev_ids)}
    n_chips = len(dev_ids)
    win = _Window(mesh_device, d2c)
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
    cap = {"on": False, "layer": None, "pending": None}
    raw = {
        "meta": {
            "case": case,
            "pos": h,
            "reps": reps,
            "chunk": CHUNK,
            "layers": list(layers),
            "n_chips": n_chips,
            "device_ids": dev_ids,
            "head": os.popen("git rev-parse --short=11 HEAD").read().strip(),
            "syn_layer": syn_layer,
        },
        "layers": {},
        "syn": {},
        "errors": [],
    }

    def rec_wrapped(*a, **kw):
        out = real_rec(*a, **kw)
        if not cap["on"]:
            return out
        L = cap["layer"]
        counts = ttnn.to_torch(a[1], mesh_composer=comp).reshape(n_chips, -1).to(torch.int64)
        ids = ttnn.to_torch(a[6], mesh_composer=comp).reshape(n_chips, -1).to(torch.int64)
        rec = {
            "counts": [[int(counts[c, e]) for e in ids[c].tolist()] for c in range(n_chips)],
            "experts": [[int(e) for e in ids[c].tolist()] for c in range(n_chips)],
            "x_shape": [int(v) for v in a[0].shape],
            "x_mem": str(a[0].memory_config().buffer_type),
            "ti_shape": [int(v) for v in a[3].shape],
            "max_tokens_per_expert": int(kw.get("max_tokens_per_expert", 0)),
        }
        try:  # the fused op again on the same inputs (the model's own call, its arena alive)

            def go():
                filler()
                for _ in range(reps + 1):
                    real_rec(*a, **kw)

            win.run(go)
            rec["rec"] = _summ(win.per_chip("rec"))
            rec["rec_raw"] = win.per_chip("rec")
            rec["ghz"] = win.ghz()
        except Exception as e:  # noqa: BLE001
            raw["errors"].append(f"L{L} rec: {e!r}"[:400])
        raw["layers"][str(L)] = rec
        cap["pending"] = (L, a, kw)
        return out

    def flat_call(x, counts, regions, gids, wgu, wd, done, kw, token_index):
        return mb.flat_routed_expert(
            x,
            counts,
            regions,
            gids,
            wgu,
            wd,
            done,
            I_DIM,
            int(kw["max_tokens_per_expert"]),
            activation=3,  # (clamped SiLU, limit 10: the model's, moe_block_v2_adapter.block_dims)
            pin=1,
            token_index=token_index,
            x_pages_per_row=H // int(x.shape[-1]),
            y_row_major=True,
            down_fp32=True,  # (the fused op's: routed_experts_combine.cpp base_flat_config)
            math_fidelity=0,  # (LoFi: the fused op's default, exact for bfp4 weights)
            layout=kw["layout"],
        )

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

    def timed_flat(call):
        outs = []

        def go():
            filler()
            for _ in range(reps + 1):
                outs.append(call())

        win.run(go)
        for y in outs:
            ttnn.deallocate(y)
        return _summ(win.per_chip("flat")), win.per_chip("flat")

    def uint_row(vals):
        return ttnn.from_torch(
            torch.tensor([vals], dtype=torch.int64),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=DRAM,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    def synthetic(a, kw, experts):
        """The flat expert alone on synthetic routings over the real dispatched rows (no token index)."""
        x, gids, wgu, wd = a[0], a[6], a[7], a[8]
        rows_avail = int(x.shape[-2]) * int(x.shape[-1]) // H
        done = done_for(kw, wgu)
        pos = {}  # global expert -> local index on its chip
        for c in range(n_chips):
            for j, e in enumerate(experts[c]):
                pos[e] = j
        cases = [("zero", 0, 0)]
        cases += [(f"all12x{n}", 12, n) for n in (1, 2, 4, 8)]
        cases += [(f"one1x{n}", 1, n) for n in (1, 4, 16, 48)]
        cases += [(f"two2x{n}", 2, n) for n in (4, 24)]
        cases += [(f"six6x{n}", 6, n) for n in (1, 4)]
        for name, k, n in cases:
            if k * n * 32 > rows_avail:
                raw["errors"].append(f"syn {name}: {k * n * 32} rows > {rows_avail}")
                continue
            counts = [0] * N_EXPERTS
            regions = [0] * N_EXPERTS
            for e, j in pos.items():
                if j < k:
                    counts[e] = n * 32
                    regions[e] = j * n * 32
            ct, rg = uint_row(counts), uint_row(regions)
            try:
                s, per = timed_flat(lambda: flat_call(x, ct, rg, gids, wgu, wd, done, kw, None))
                raw["syn"][name] = {"experts": k, "tiles_each": n, "flat": s, "flat_raw": per, "ghz": win.ghz()}
                print(
                    f"MI1 syn {name}: flat max chip {s['max']:.0f} us, median chip {s['med']:.0f}, min {s['min']:.0f}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                raw["errors"].append(f"syn {name}: {e!r}"[:400])
            ttnn.deallocate(ct)
            ttnn.deallocate(rg)

    def layer_wrapped(i, *a, **k):
        cap["layer"] = int(i)
        out = real_layer(i, *a, **k)
        pend, cap["pending"] = cap["pending"], None
        if cap["on"] and pend is not None:  # the layer is done: its arena is freed, the head's buffers still its
            L, ra, rkw = pend
            rec = raw["layers"][str(L)]
            try:
                done = done_for(rkw, ra[7])
                s, per = timed_flat(lambda: flat_call(ra[0], ra[1], ra[2], ra[6], ra[7], ra[8], done, rkw, ra[3]))
                rec["flat"], rec["flat_raw"] = s, per
            except Exception as e:  # noqa: BLE001
                raw["errors"].append(f"L{L} flat: {e!r}"[:400])
            if syn_on and L == syn_layer and not raw["syn"]:
                synthetic(ra, rkw, rec["experts"])
            tiles = [sum(-(-v // 32) for v in cs) for cs in rec["counts"]]
            print(
                f"MI1 L{L}: rec max chip {rec.get('rec', {}).get('max', -1):.0f} us; flat alone max chip "
                f"{rec.get('flat', {}).get('max', -1):.0f} (chip {rec.get('flat', {}).get('argmax', -1)}) median "
                f"{rec.get('flat', {}).get('med', -1):.0f} min {rec.get('flat', {}).get('min', -1):.0f}; tiles max "
                f"{max(tiles)} mean {sum(tiles) / len(tiles):.1f}",
                flush=True,
            )
        return out

    monkeypatch.setattr(mb, "routed_experts_combine", rec_wrapped)
    had_layer = model.__dict__.get("layer")
    model.layer = layer_wrapped
    t_all = time.time()
    try:
        with _pc.packed("on"), _pc.switch("PACKED_GLUED", "on"):
            cell = WD.Cell(runtime, kv, mesh_device, layers, case, h, text, False, "harness")
            for _ in range(n_warm):  # (warm: every program of the cell built)
                WD._run(cell, True, "plain")
                WD._run(cell, False, "plain")
            WD._run(cell, True, "plain")
            cap["on"] = True
            try:
                WD._run(cell, False, "plain")
            finally:
                cap["on"] = False
    finally:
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
        print(f"MI1 error: {e}", flush=True)
    summary = analyse(raw)
    for line in report_lines(summary):
        print(line, flush=True)

    # the raw record: results/ when gzipped under 500 KB (commit-size rule), else /scratch
    blob = gzip.compress(json.dumps(raw).encode())
    target = metrics.results_dir() / f"{metrics.record_task()}_probe_raw.json.gz"
    if len(blob) >= 500_000:
        target = os.environ.get("MI1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/mi1/mi1_raw.json.gz"
    os.makedirs(os.path.dirname(str(target)), exist_ok=True)
    with open(target, "wb") as f:
        f.write(blob)
    summary["raw"] = str(target)
    metrics.record_json("probe", summary)
    t = summary["totals"]
    metrics.record("mi1_rec_ms_chunk", t["rec_max_ms"])
    metrics.record("mi1_flat_max_ms_chunk", t["flat_max_ms"])
    metrics.record("mi1_flat_mean_chip_ms_chunk", t["flat_mean_ms"])
    metrics.record("mi1_errors", len(raw["errors"]))
    print(f"MI1 raw -> {target} ({len(blob) / 1e3:.0f} KB), {raw['meta']['seconds']} s", flush=True)
    assert raw["layers"], "no MoE layer was captured"
    assert all("rec" in L and "flat" in L for L in raw["layers"].values()), raw["errors"]


# ------------------------------------------------------------------------------------------------- offline analysis
def _wd6_layers(path: str = WD6, key: str = "4x2k|steady|131072") -> dict | None:
    """WD.6's in-chunk program times of the MoE ops by MoE layer (median over its profiled runs): {op: [(max chip us,
    min chip us, median chip us)]}."""
    if not os.path.exists(path):
        return None
    d = json.load(gzip.open(path))
    if key not in d:
        return None
    per = {op: {} for op in OPS}
    for run in d[key]["prof"]:
        d2c = {int(k): v for k, v in run["dev_to_chip"].items()}
        recs = {}
        for r in run["recs"]:
            recs.setdefault(r[0], {})[d2c[r[1]]] = (r[3], r[4])
        idx = {op: 0 for op in OPS}
        for call in run["calls"]:
            op = str(call[0]).split(".")[-1]
            if op not in OPS:
                continue
            chips = {}
            for oid in range(*call[4]):
                chips.update(recs.get(oid, {}))
            us = [(e - s) / 1e3 for s, e in chips.values()]
            if us:
                per[op].setdefault(idx[op], []).append((max(us), min(us), _med(us)))
            idx[op] += 1
    return {
        op: [tuple(round(_med([x[j] for x in v[li]]), 1) for j in range(3)) for li in sorted(v)]
        for op, v in per.items()
    }


def _fit(points):
    """least squares us = c0 + a x active + b x tiles over (active, tiles, us) points: (c0, a, b, r2)."""
    import numpy as np

    if len(points) < 4:
        return None
    X = np.array([[1.0, p[0], p[1]] for p in points])
    y = np.array([p[2] for p in points])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss = float(((y - y.mean()) ** 2).sum()) or 1.0
    return tuple(round(float(v), 2) for v in coef) + (round(1 - float(((y - pred) ** 2).sum()) / ss, 3),)


def analyse(raw: dict) -> dict:
    """The report's numbers from a raw record (pure Python)."""
    n_chips = raw["meta"]["n_chips"]
    wd6 = _wd6_layers()
    rows, pts = [], []
    ghz = _med([L.get("ghz", 0) for L in raw["layers"].values() if L.get("ghz")]) or 1.35
    peak_flops_chip = (GATE_UP_CORES + DOWN_CORES) * LOFI_FLOP_CYCLE * ghz * 1e9
    for li, (lk, L) in enumerate(sorted(raw["layers"].items(), key=lambda kv: int(kv[0]))):
        tiles = [sum(-(-v // 32) for v in cs) for cs in L["counts"]]
        rows_c = [sum(cs) for cs in L["counts"]]
        active = [sum(1 for v in cs if v) for cs in L["counts"]]
        expert_max = max(max(cs) for cs in L["counts"])
        flat = L.get("flat", {})
        fchips = {int(c): v for c, v in flat.get("chips", {}).items()}
        for c in range(n_chips):
            if c in fchips:
                pts.append((active[c], tiles[c], fchips[c]))
        busiest = max(range(n_chips), key=lambda c: tiles[c])
        slow = flat.get("argmax", -1)
        rec_max = L.get("rec", {}).get("max", 0.0)
        row = {
            "layer": int(lk),
            "rec_us": rec_max,
            "rec_min_us": L.get("rec", {}).get("min", 0.0),
            "flat_max_us": flat.get("max", 0.0),
            "flat_med_us": flat.get("med", 0.0),
            "flat_min_us": flat.get("min", 0.0),
            "flat_slow_chip": slow,
            "slow_chip_tiles": tiles[slow] if 0 <= slow < n_chips else -1,
            "slow_chip_active": active[slow] if 0 <= slow < n_chips else -1,
            "tiles_max": max(tiles),
            "tiles_mean": round(sum(tiles) / n_chips, 1),
            "tiles_balanced": -(-sum(rows_c) // (32 * n_chips)),
            "busiest_chip": busiest,
            "rows_total": sum(rows_c),
            "rows_max": max(rows_c),
            "active_mean": round(sum(active) / n_chips, 2),
            "active_max": max(active),
            "expert_max_rows": expert_max,
        }
        if wd6 and li < len(wd6["routed_experts_combine"]):
            row["inchunk_rec_max_us"], row["inchunk_rec_min_us"], _ = wd6["routed_experts_combine"][li]
        # roofline of the busiest-time chip (flat alone) and of the fused call
        if 0 <= slow < n_chips and flat.get("max"):
            t = flat["max"] * 1e-6
            row["slow_chip_weight_GBs"] = round(active[slow] * EXPERT_BYTES / t / 1e9, 1)
            row["slow_chip_flop_frac"] = round(tiles[slow] * 32 * ROW_FLOP / t / peak_flops_chip, 3)
        if rec_max:
            t = rec_max * 1e-6
            row["rec_weight_GBs_max_chip"] = round(max(a * EXPERT_BYTES for a in active) / t / 1e9, 1)
            row["rec_flop_frac_busiest"] = round(max(tiles) * 32 * ROW_FLOP / t / peak_flops_chip, 3)
        rows.append(row)
    s = lambda k: round(sum(r.get(k, 0.0) for r in rows) / 1e3, 3)  # noqa: E731
    flat_mean = round(
        sum(_med(list(L.get("flat", {}).get("chips", {}).values()) or [0]) for L in raw["layers"].values()) / 1e3, 3
    )
    n_layers = len(rows)
    weight_bytes_chip = sum(r["active_mean"] for r in rows) * EXPERT_BYTES
    totals = {
        "layers": n_layers,
        "rec_max_ms": s("rec_us"),
        "inchunk_rec_max_ms": s("inchunk_rec_max_us"),
        "inchunk_rec_min_ms": s("inchunk_rec_min_us"),
        "flat_max_ms": s("flat_max_us"),
        "flat_med_ms": s("flat_med_us"),
        "flat_min_ms": s("flat_min_us"),
        "flat_mean_ms": flat_mean,
        "weight_floor_12_ms": round(n_layers * 12 * EXPERT_BYTES / (DRAM_GBS * 1e9) * 1e3, 3),
        "weight_bytes_chip_GB": round(weight_bytes_chip / 1e9, 3),
        "rows_chunk_layer": rows[0]["rows_total"] if rows else 0,
        "tiles_max_sum": sum(r["tiles_max"] for r in rows),
        "tiles_balanced_sum": sum(r["tiles_balanced"] for r in rows),
        "tiles_mean_sum": round(sum(r["tiles_mean"] for r in rows), 1),
        "flops_chunk_chip_mean_G": round(sum(r["rows_total"] for r in rows) * ROW_FLOP / n_chips / 1e9, 1),
        "peak_tflops_chip_80cores": round(peak_flops_chip / 1e12, 1),
        "ghz": ghz,
    }
    totals["mm_floor_mean_ms"] = round(totals["flops_chunk_chip_mean_G"] * 1e9 / peak_flops_chip * 1e3, 3)
    fit = _fit(pts)
    syn = {}
    for name, v in raw.get("syn", {}).items():
        syn[name] = {
            "experts": v["experts"],
            "tiles_each": v["tiles_each"],
            "max_us": v["flat"]["max"],
            "med_us": v["flat"]["med"],
            "min_us": v["flat"]["min"],
        }
        if v["experts"]:
            t = v["flat"]["med"] * 1e-6
            syn[name]["weight_GBs"] = round(v["experts"] * EXPERT_BYTES / t / 1e9, 1)
            syn[name]["flop_frac"] = round(v["experts"] * v["tiles_each"] * 32 * ROW_FLOP / t / peak_flops_chip, 3)
    return {"meta": raw["meta"], "totals": totals, "fit_flat_chip": fit, "layers": rows, "syn": syn,
            "errors": raw.get("errors", [])}  # fmt: skip


def report_lines(sm: dict) -> list:
    t = sm["totals"]
    out = [
        f"MI1 totals ({t['layers']} MoE layers): rec re-call max chip {t['rec_max_ms']} ms a chunk (in-chunk WD.6 "
        f"{t['inchunk_rec_max_ms']} max / {t['inchunk_rec_min_ms']} min chip); flat alone max chip {t['flat_max_ms']}, "
        f"median chip {t['flat_med_ms']}, min chip {t['flat_min_ms']}; weight floor (12 experts at {DRAM_GBS:.0f} GB/s) "
        f"{t['weight_floor_12_ms']}; matmul floor at the mean chip's rows {t['mm_floor_mean_ms']} ms; tiles max sum "
        f"{t['tiles_max_sum']} vs balanced {t['tiles_balanced_sum']}",
        f"MI1 fit flat per chip: us = c0 + a x active + b x tiles: {sm['fit_flat_chip']}",
    ]
    for name, v in sm["syn"].items():
        out.append(f"MI1 syn {name}: {v}")
    for r in sm["layers"]:
        out.append(f"MI1 layer {r}")
    return out
