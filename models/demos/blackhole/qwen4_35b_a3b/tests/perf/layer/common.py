# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B4-LAYER0 script plumbing: repo chdir (JIT kernel paths), jsonl records, SIGTERM-clean exit, one-chip open, trace timing."""

import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
OUTDIR = Path(os.environ.get("QWEN4_LAYER_OUT", "/home/ttuser/ssinghal/qwen4_program/b4/b4-layer0"))

STOP = {"flag": False}


def _term(*_):
    STOP["flag"] = True
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)


class Rec:
    def __init__(self, label, out=None):
        self.path = Path(out) if out else OUTDIR / "logs" / f"{label}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.label = label

    def __call__(self, **k):
        k.setdefault("label", self.label)
        line = json.dumps(k, default=str)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def pcc(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


def open_chip(trace_mb: int = 128):
    import ttnn

    return ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=trace_mb << 20)


def trace_replay(mesh, fn, *, reps=1, secs=3.0, min_windows=8, replays=5, warm=2):
    """``fn()`` = ONE traced unit (may rely on carried state). Compile/first call timed separately, then ``reps`` units are
    captured in one trace and replayed in windows of ``replays``; us per unit median / min / max."""
    import ttnn

    t0 = time.perf_counter()
    fn()
    ttnn.synchronize_device(mesh)
    first_ms = (time.perf_counter() - t0) * 1e3
    for _ in range(warm - 1):
        fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(reps):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins, t_end = [], time.time() + secs
    while time.time() < t_end or len(wins) < min_windows:
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (replays * reps) * 1e6)
    ttnn.release_trace(mesh, tid)
    wins.sort()
    return dict(
        median_us=round(wins[len(wins) // 2], 2),
        min_us=round(wins[0], 2),
        max_us=round(wins[-1], 2),
        windows=len(wins),
        first_ms=round(first_ms, 1),
        reps=reps,
    )


def trace_fit(mesh, fn, reps=(2, 6), **kw):
    """Per-unit time free of the fixed per-replay launch cost F: ``total(r) = F + r * T`` is measured at two ``reps`` values (median
    window time x r) and solved for T and F.  Returns dict(T_us, F_us, medians={reps: us per unit}, totals={reps: us}).
    """
    r1, r2 = reps
    a = trace_replay(mesh, fn, reps=r1, **kw)
    b = trace_replay(mesh, fn, reps=r2, **kw)
    t1, t2 = a["median_us"] * r1, b["median_us"] * r2
    T = (t2 - t1) / (r2 - r1)
    return dict(
        T_us=round(T, 2), F_us=round(t1 - r1 * T, 2),
        per_unit_median={r1: a["median_us"], r2: b["median_us"]}, min_us={r1: a["min_us"], r2: b["min_us"]},
        windows={r1: a["windows"], r2: b["windows"]},
    )  # fmt: skip
