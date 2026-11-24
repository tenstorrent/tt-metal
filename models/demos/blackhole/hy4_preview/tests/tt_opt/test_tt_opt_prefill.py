# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt-opt harness of the Hy4-Preview PREFILL window (agent hy4opt, 2026-11-24).

Window = ONE steady-state 512-token chunk (chunk 1, start=512, of a 1024-token call) through the chain layers of a LAYER SUBSET (HY4_SERVE_LAYERS=5: L0 dense+full indexer, L1 routed MoE + full
indexer, L2-4 routed MoE + shared indexer), 4 mesh rows x 512 tokens (the served config: Hy4PoolPrefill._chunk always runs rows=4). The MTP layer / head are NOT in the window (+1/79 of a chunk).
The engine is booted like the demo (in-process Hy4Engine, product flags from the container env) WITHOUT eng.warm() (decode traces are not needed). Outputs of this subset are timing-only (not text).

    test_prefill_tracy    Tracy: warm call (compiles), flush, PREFILL_START / PREFILL_END signposts around the window            (profile command)
    test_prefill_latency  eager wall of the window, device-synced: prints TRACE_STAGE_MS[prefill]=<ms> (median of REPS calls)  (latency command; eager path has no trace: this is host dispatch + device)
    test_prefill_gate     x4 (the 4 mesh-row streams) after the subset for chunk 0 and chunk 1 vs a golden written by the unmodified tree (TT_OPT_GOLDEN=write); PCC >= TT_OPT_PCC and report exactness

Env: TT_OPT_GOLDEN_DIR, TT_OPT_GOLDEN=write|check, TT_OPT_PCC (0.9999), TT_OPT_REPS (6), MAXLEN (65536), K (3).
"""
import os
import statistics
import sys
import time

import pytest
import torch

_FW_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 6)))
if _FW_ROOT not in sys.path:
    sys.path.insert(0, _FW_ROOT)

import ttnn

MAXLEN = int(os.environ.get("MAXLEN", "65536"))
K = int(os.environ.get("K", "3"))
REPS = int(os.environ.get("TT_OPT_REPS", "6"))
GOLDEN_DIR = os.environ.get("TT_OPT_GOLDEN_DIR", "/tmp/hy4opt_golden")
PCC_MIN = float(os.environ.get("TT_OPT_PCC", "0.9999"))
SEED = 51
PF = 512


def _log(m):
    print(m, flush=True)


def _boot():
    from models.demos.blackhole.hy4_preview.tests.dev_common import close_mesh, open_mesh
    from models.demos.blackhole.hy4_preview.tt.hy4_serve_engine import Hy4Engine

    md = open_mesh(trace=int(float(os.environ.get("TRACE_BYTES", "1900e6"))))
    t0 = time.time()
    eng = Hy4Engine(md, 4, MAXLEN, k=K)
    _log(f"HARNESS built {time.time() - t0:.1f}s layers={[ly.L for ly in eng.ch.layers]}")
    if os.environ.get("TT_OPT_WARM", "0") == "1":
        eng.warm()
    return md, eng, close_mesh


class _Win:
    """wraps ch.prefill: on the window chunk (start == 512) signposts / timing; captures x4 of every chunk when asked."""

    def __init__(self, md, eng, signposts=False, capture=False):
        self.md, self.eng, self.signposts, self.capture = md, eng, signposts, capture
        self.on = False
        self.rec = []  # (host_s, synced_s) of the window chunk per call
        self.x4 = {}  # start -> [4 torch tensors]
        ch = eng.ch
        orig = ch.prefill

        def w(ids, start=0, ids_by_layer=None, taps=None, layers=None):
            win = self.on and start == PF
            if win:
                ttnn.synchronize_device(md)
                if self.signposts:
                    from tracy import signpost

                    ttnn.ReadDeviceProfiler(md)
                    signpost("PREFILL_START")
                t0 = time.perf_counter()
            x4, ibl = orig(ids, start=start, ids_by_layer=ids_by_layer, taps=taps, layers=layers)
            if win:
                t1 = time.perf_counter()
                ttnn.synchronize_device(md)
                t2 = time.perf_counter()
                if self.signposts:
                    from tracy import signpost

                    signpost("PREFILL_END")
                    ttnn.ReadDeviceProfiler(md)
                    kd = os.environ.get("TT_OPT_KPROF_DIR")
                    if kd:  # fast kernel-sum mode (no Tracy): keep the device report of exactly this window
                        import glob
                        import shutil

                        fs = glob.glob("/home/container_app_user/tt-metal/generated/profiler/**/cpp_device_perf_report.csv", recursive=True)
                        shutil.copy(max(fs, key=os.path.getmtime), os.path.join(kd, "window.csv"))
                self.rec.append((t1 - t0, t2 - t0))
            if self.capture and self.on:
                devs = ttnn.get_device_tensors(x4)
                cols = int(md.shape[1])
                self.x4[start] = [ttnn.to_torch(devs[r * cols]).float() for r in range(int(md.shape[0]))]
            return x4, ibl

        ch.prefill = w
        self._orig = (ch, orig)

    def close(self):
        ch, orig = self._orig
        ch.prefill = orig


def _prompts(rows=4):
    from models.demos.blackhole.hy4_preview.demo import scenarios as S

    return {r: S.prompt(SEED + r, 2 * PF) for r in range(rows)}


def _setup(eng):
    from models.demos.blackhole.hy4_preview.demo import scenario_chunked as SC
    from models.demos.blackhole.hy4_preview.demo import scenarios as S

    ctx = S.Ctx(eng)
    S.set_pfx(ctx, False)
    SC._hybrid_off(ctx)
    return ctx, S


def _call(eng, S, pr):
    S.release_all(eng)
    eng.prefill(pr)
    S.release_all(eng)


@pytest.mark.timeout(7200)
@torch.no_grad()
def test_prefill_tracy():
    md, eng, close_mesh = _boot()
    try:
        ctx, S = _setup(eng)
        pr = _prompts()
        ttnn.synchronize_device(md)
        ttnn.ReadDeviceProfiler(md)  # drain the setup's device data; no warm call (JIT cache is warm; every profiled op costs Tracy volume)
        w = _Win(md, eng, signposts=True)
        w.on = True
        _call(eng, S, pr)
        w.on = False
        _log(f"TT_OPT_WORKLOAD rows=4 chunk={PF} layers={[ly.L for ly in eng.ch.layers]}")
        _log(f"HARNESS window host_ms={1e3 * w.rec[-1][0]:.2f} synced_ms={1e3 * w.rec[-1][1]:.2f}")
    finally:
        close_mesh(md)


@pytest.mark.timeout(7200)
@torch.no_grad()
def test_prefill_latency():
    md, eng, close_mesh = _boot()
    try:
        ctx, S = _setup(eng)
        pr = _prompts()
        _call(eng, S, pr)
        w = _Win(md, eng)
        w.on = True
        for _ in range(REPS):
            _call(eng, S, pr)
        w.on = False
        host = [1e3 * a for a, b in w.rec]
        syn = [1e3 * b for a, b in w.rec]
        _log(f"HARNESS host_ms={[round(x, 2) for x in host]} synced_ms={[round(x, 2) for x in syn]}")
        _log(f"TRACE_STAGE_MS[prefill]={statistics.median(syn):.3f}")
        _log(f"TRACE_HOST_MS[prefill]={statistics.median(host):.3f}")
    finally:
        close_mesh(md)


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else (1.0 if torch.equal(a, b) else 0.0)


@pytest.mark.timeout(7200)
@torch.no_grad()
def test_prefill_gate():
    md, eng, close_mesh = _boot()
    try:
        ctx, S = _setup(eng)
        pr = _prompts()
        _call(eng, S, pr)  # warm
        w = _Win(md, eng, capture=True)
        w.on = True
        _call(eng, S, pr)
        w.on = False
        got = {s: torch.stack(v) for s, v in w.x4.items()}
        os.makedirs(GOLDEN_DIR, exist_ok=True)
        path = os.path.join(GOLDEN_DIR, "x4.pt")
        if os.environ.get("TT_OPT_GOLDEN", "check") == "write":
            torch.save(got, path)
            _log(f"GATE golden written {path} shapes={ {s: tuple(t.shape) for s, t in got.items()} }")
            return
        gold = torch.load(path)
        bad = []
        for s in sorted(gold):
            g, x = gold[s], got[s]
            assert g.shape == x.shape, (s, g.shape, x.shape)
            fin = bool(torch.isfinite(x).all())
            pcc = _pcc(x, g)
            exact = bool(torch.equal(x, g))
            mx = float((x - g).abs().max())
            _log(f"GATE_SCORE start={s} pcc={pcc:.6f} exact={exact} maxabs={mx:.4g} finite={fin}")
            if not fin or pcc < PCC_MIN:
                bad.append((s, pcc))
        assert not bad, f"x4 PCC below {PCC_MIN} or non-finite: {bad}"
    finally:
        close_mesh(md)
