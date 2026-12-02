# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CV.1 (OWNER 2026-12-02): the single 5120 serving wall at one history (default 524288), over many timed runs, with each
run split into host enqueue and device tail, so a scatter between runs can be placed (host or device). Measurement only:
no model change; the same file runs on model_bringup and on model_bringup_batching (MB from a worktree).

It runs tests/test_skip_positions.py's own test at SKIP_POS=CV1_POS (its PB.9C serving column: runtime.prefill_chunk with
the D2H ack a layer, the real previous chunk first, slot 0) with that file's environment (DS41_DECODER_SKIP=decode,
DS41_POS_DYNAMIC=on, DS41_ENGRAM_TABLE=resident, BRINGUP_POS_TOKENS=agentic_cc, BRINGUP_CHUNK=5120) and two changes,
both test-side: ladder_common.SERVING_RUNS = CV1_SERVING_RUNS (default 30, the ladder's 5), and ladder_common.time_kind
wrapped to keep per timed run:
    wall        the serving wall (first host call to the sync after the last layer; the ladder's number)
    enqueue     time inside runtime.prefill_chunk (host: un-shuffle, begin_chunk, the layers' enqueue, the ack ops)
    tail        wall - enqueue (the device still running after the host returned: device-bound part)
    prev_enq    the untimed previous chunk's enqueue
    gc_ms       Python garbage-collector time during the run (gc.callbacks)
    load1       the host's 1-minute load average after the run
    calls       the timed chunk's model calls inside prefill_chunk (begin_chunk, reorder_ids, embed, each layer, free),
                host ms each, and rest = enqueue - their sum (the runtime's own Python: un-shuffle, note_tokens, the
                D2H ack ops); a run slower than the median by > 3 ms prints its calls next to the median run's
Metrics (p = CV1_POS): cv1_serving_wall_ms_p<p> (median), cv1_serving_wall_p90_ms_p<p>, cv1_serving_wall_runs_p<p>,
cv1_serving_enqueue_ms_runs_p<p>, cv1_serving_tail_ms_runs_p<p>, cv1_serving_gc_ms_runs_p<p>, cv1_serving_detail_p<p>
(every run's split); test_skip_positions' own steady / resumed / serving metrics at p as well.

    BRINGUP_CHUNK=5120 DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc \\
    DS41_DECODER_SKIP=decode CV1_POS=524288 CV1_SERVING_RUNS=30 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_cv1_serving_wall.py
"""

from __future__ import annotations

import gc
import importlib
import os
import time

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as TSP

BATCH_SHARED = True  # FIX.29: takes the model of a bring-up batch process (core/batch.shareable)
BATCH_ITEM_VARS = ("CV1_POS", "CV1_SERVING_RUNS")


def _ladder_common():
    """tests/packed/ladder_common (model_bringup_batching) or tests/ladder_common (model_bringup)."""
    for name in (
        "models.demos.deepseek_v41_flash_d_p.tests.packed.ladder_common",
        "models.demos.deepseek_v41_flash_d_p.tests.ladder_common",
    ):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError("ladder_common")


def _pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


@mesh_parametrize(timeout_s=4 * 3600)
def test_cv1_serving_wall(mesh_device, monkeypatch):
    pos = int(os.environ.get("CV1_POS", "524288"))
    runs = int(os.environ.get("CV1_SERVING_RUNS", "30"))
    monkeypatch.setenv("SKIP_POS", str(pos))
    LC = _ladder_common()
    monkeypatch.setattr(LC, "SERVING_RUNS", runs)

    enq = []  # every prefill_chunk call's host time, ms
    gc_ms = [0.0]
    gc_t0 = [0.0]

    def _gc_cb(phase, info):
        if phase == "start":
            gc_t0[0] = time.perf_counter()
        else:
            gc_ms[0] += (time.perf_counter() - gc_t0[0]) * 1e3

    orig_runtime = TSP._runtime
    calls = []  # every prefill_chunk call's model calls [(name, ms)]
    cur = [None]

    def timed_call(name, fn):
        def wrapped(*a, **kw):
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                if cur[0] is not None:
                    label = f"{name}{a[0]:02d}" if name == "layer" and a and isinstance(a[0], int) else name
                    cur[0].append((label, round((time.perf_counter() - t0) * 1e3, 3)))

        return wrapped

    def runtime_timed(*a, **kw):
        rt = orig_runtime(*a, **kw)
        runtime = rt[0]
        inner = runtime.prefill_chunk
        model = runtime.model
        for name in ("begin_chunk", "reorder_ids", "embed", "layer", "free"):
            if hasattr(model, name):
                monkeypatch.setattr(model, name, timed_call(name, getattr(model, name)))

        def prefill_chunk(*pa, **pk):
            cur[0] = []
            t0 = time.perf_counter()
            try:
                return inner(*pa, **pk)
            finally:
                enq.append((time.perf_counter() - t0) * 1e3)
                calls.append(cur[0])
                cur[0] = None

        runtime.prefill_chunk = prefill_chunk
        return rt

    monkeypatch.setattr(TSP, "_runtime", runtime_timed)

    orig_time_kind = LC.time_kind
    detail = []

    def time_kind(mesh, one_run, runs=None):
        def run_d():
            n0, g0 = len(enq), gc_ms[0]
            w = one_run()
            mine = enq[n0:]
            e = mine[-1] if mine else float("nan")
            cl = calls[-1] if mine else []
            detail.append(
                {
                    "wall": w,
                    "enqueue": round(e, 2),
                    "tail": round(w - e, 2),
                    "prev_enq": round(mine[0], 2) if len(mine) > 1 else None,
                    "gc_ms": round(gc_ms[0] - g0, 2),
                    "load1": round(os.getloadavg()[0], 2),
                    "calls": cl,
                    "rest": round(e - sum(ms for _, ms in cl), 2),
                }
            )
            return w

        res = orig_time_kind(mesh, run_d, runs=runs)
        res["detail"] = detail[-len(res["runs"]) :]
        if runs == LC.SERVING_RUNS:
            TIMED.append(res)
        return res

    TIMED = []
    monkeypatch.setattr(LC, "time_kind", time_kind)
    gc.callbacks.append(_gc_cb)
    try:
        TSP.test_skip_positions(mesh_device, monkeypatch)
    finally:
        gc.callbacks.remove(_gc_cb)
    assert TIMED, "the serving column did not run (LADDER_SERVING off, or the point did not fit)"
    res = TIMED[-1]
    walls = res["runs"]
    det = res["detail"]
    ens = [d["enqueue"] for d in det]
    tails = [d["tail"] for d in det]
    med, p90 = _pct(walls, 0.5), _pct(walls, 0.9)
    metrics.record(f"cv1_serving_wall_ms_p{pos}", med)
    metrics.record(f"cv1_serving_wall_p90_ms_p{pos}", p90)
    metrics.record(f"cv1_serving_wall_max_ms_p{pos}", max(walls))
    metrics.record(f"cv1_serving_wall_runs_p{pos}", walls)
    metrics.record(f"cv1_serving_enqueue_ms_runs_p{pos}", ens)
    metrics.record(f"cv1_serving_tail_ms_runs_p{pos}", tails)
    metrics.record(f"cv1_serving_gc_ms_runs_p{pos}", [d["gc_ms"] for d in det])
    metrics.record(f"cv1_serving_detail_p{pos}", [{k: v for k, v in d.items() if k != "calls"} for d in det])
    print(f"CV1 serving wall p{pos}: {len(walls)} runs, median {med} ms, p90 {p90}, max {max(walls)}, min {min(walls)}")
    print(
        f"CV1 enqueue median {_pct(ens, 0.5):.2f} p90 {_pct(ens, 0.9):.2f}; tail median {_pct(tails, 0.5):.2f} p90 {_pct(tails, 0.9):.2f}"
    )
    for k, d in enumerate(det):
        print(f"CV1 run {k:2d}: { {x: y for x, y in d.items() if x != 'calls'} }")
    ref = sorted(det, key=lambda d: d["wall"])[len(det) // 2]  # the median run
    base = dict(ref["calls"])
    slow = []
    for k, d in enumerate(det):
        if d["wall"] <= med + 3:
            continue
        diffs = sorted(((ms - base.get(n, 0.0), n, ms) for n, ms in d["calls"]), reverse=True)[:6]
        slow.append({"run": k, "wall": d["wall"], "rest": d["rest"], "rest_median_run": ref["rest"], "top": diffs})
        print(
            f"CV1 SLOW run {k}: wall {d['wall']} (median run {ref['wall']}), enqueue {d['enqueue']} vs {ref['enqueue']}, "
            f"rest {d['rest']} vs {ref['rest']}; calls most over the median run's (+ms, call, ms): "
            + ", ".join(f"(+{x:.2f}, {n}, {ms:.2f})" for x, n, ms in diffs)
        )
    metrics.record(f"cv1_serving_slow_runs_p{pos}", slow)
    assert len(walls) >= 20, f"{len(walls)} timed runs (wants >= 20)"
