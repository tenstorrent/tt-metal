# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-F host-cost microbenchmark, no device: what the adapter itself costs per round (``decode_forward`` + ``propose_draft_tokens``) at K = 1 / 3 / 7 and n live rows against a model whose round is FREE
(its launch / read return a preallocated output), so every microsecond measured is adapter Python + numpy.  The question it answers (the K=7 objective: c = ms added per extra column of the round, round = 20.2 + 6c at B = 4, K = 7): is the adapter's per-ROW cost flat
in the round width W (O(1) in W per row), and how many us per extra column does it add?  The plugin's own walk, the model's feeds / device time and the PLE host gather are NOT here (see DFLASH2_PLAN K-F).

  PYTHONPATH=. nice -n 19 taskset -c 4-7 python_env/bin/python models/demos/blackhole/qwen4_35b_a3b/tests/perf/host_path/bench_adapter_wide_host.py [--reps N] [--json out.json]

Modes: ``plain`` = a model that neither folds nor splits (the commit is its own call at propose), ``kf`` = the stage-1 K-F model (folded commit, split launch / read with the overlap window, one packed feed block, prefetch).
All rows accept every draft (the worst case for O(W) work: commit length W, every column real).
"""

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "server"))
import fake_mtp as fk  # noqa: E402
import fake_wide as fw  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import Qwen4MTPForCausalLM  # noqa: E402

CONTEXT = 1 << 20
PLACEHOLDER = -1


class FreeModel:
    """A K-draft model whose rounds cost nothing: the adapter's own Python is all that is left."""

    uses_ple = True

    def __init__(self, B, K, kf):
        self.B, self.K = B, K
        self.wide_widths = (1 + K,)
        self.commit_folds = self.split_round = self.takes_feed = kf
        if kf:
            self.prefetch_candidates = lambda stage: stage.cand_pos
        self.opts = SimpleNamespace(context=CONTEXT, live=B)
        self.parts = SimpleNamespace(ple_host=SimpleNamespace(contexts=np.zeros((B, 2), dtype=np.int64)))
        self.s = np.zeros(B, dtype=np.int64)
        self._out = wide.WideOut(
            y=np.zeros((B, 1 + K), dtype=np.int64),
            width=1 + K,
            ctx_after=None,
            taps=None,
            drafts_by_adv=None,
            device_adv=None,
        )

    def round_wide(self, x, d, pos, width, commit=None, feed=None):
        return self._out

    def launch_wide(self, x, d, pos, width, commit=None, feed=None):
        return self._out

    def read_wide(self, h):
        return h

    def commit_wide(self, pos, adv):
        pass

    def reset_state(self):
        pass

    def close(self):
        pass


class FreeDrafter:
    def __init__(self, B, K):
        self.ids = np.zeros((B, K), dtype=np.int64)

    def propose(self, ro, adv, live, K):
        return wide.DraftResult(ids=self.ids, num_valid=None)


def build(B, K, kf):
    os.environ[wide.ENV] = str(K)
    model = FreeModel(B, K, kf)
    drv = fk.FakeDriver(model)
    ms = type("MS", (), {"reset_programs": classmethod(lambda cls: None)})
    return Qwen4MTPForCausalLM(model, drv, None, B, CONTEXT, mrope=True, ms_cls=ms, drafter=FreeDrafter(B, K))


def rounds(B, K, n, count):
    """``count`` plugin-shaped verify blocks (n live rows of B, all K drafts offered), pre-built so the timed region is the adapter alone."""
    W = 1 + K
    nv = torch.zeros(B, dtype=torch.int32)
    nv[:n] = K
    ac = torch.ones(B, dtype=torch.int32)
    ac[:n] = W
    tok = torch.full((B, W), PLACEHOLDER, dtype=torch.int32)
    tok[:n] = 0  # the toy model's argmax is 0 everywhere: every draft is accepted
    committed = torch.zeros(B, W, dtype=torch.int32)
    out = []
    for i in range(count):
        pos = torch.full((B, W), -1, dtype=torch.int32)
        pos[:n] = (100 + i * W + torch.arange(W, dtype=torch.int32))[None, :]
        cpos = pos + W
        out.append((tok, pos, nv, ac, committed, cpos, ac))
    return out


def run(B, K, n, kf, reps, warm, clock):
    a = build(B, K, kf)
    blocks = rounds(B, K, n, reps + warm)
    times = np.zeros(reps, dtype=np.int64)
    gc.collect()
    gc.disable()
    for i, (tok, pos, nv, ac, committed, cpos, counts) in enumerate(blocks):
        t0 = clock()
        a.decode_forward(
            tok,
            pos,
            spec_mode="argmax_ids",
            num_valid_drafts=nv,
            accepted_counts=ac,
            reload_inputs=True,
            reload_page_table=False,
            read_from_device=False,
        )
        a.propose_draft_tokens(K, committed, cpos, counts, hidden=None)
        t1 = clock()
        if i >= warm:
            times[i - warm] = t1 - t0
    gc.enable()
    assert a.stats.rounds == reps + warm and (
        a._wide.adv_hist[1 + K] == (reps + warm) * n
    )  # every round committed 1 + K rows on each live row
    return float(np.median(times)) / 1e3, float(np.percentile(times, 90)) / 1e3  # us / round (median, p90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3000)
    ap.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="independent runs per cell (the cell is the lowest of their medians: a loaded box only adds time)",
    )
    ap.add_argument(
        "--clock",
        choices=("thread", "wall"),
        default="thread",
        help="thread = this thread's CPU time (immune to a loaded box); wall = perf_counter",
    )
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    clock = time.thread_time_ns if args.clock == "thread" else time.perf_counter_ns
    spec = fw.real_spec_decode() or fw.standin_spec_decode()
    mp = pytest_monkeypatch()
    fw.install(mp, spec)
    load = os.getloadavg()[0]
    cells = []
    for kf in (False, True):
        for B, K, ns in ((4, 1, (1, 2, 4)), (4, 3, (1, 2, 4)), (4, 7, (1, 2, 4)), (8, 3, (4, 8)), (16, 1, (8, 16))):
            for n in ns:
                runs = [run(B, K, n, kf, args.reps, 300, clock) for _ in range(args.repeat)]
                med, p90 = min(r[0] for r in runs), statistics.median(
                    r[1] for r in runs
                )  # the floor of the runs' medians (a shared box adds, never subtracts), and the typical p90
                cells.append(
                    dict(
                        mode="kf" if kf else "plain",
                        B=B,
                        K=K,
                        W=1 + K,
                        n=n,
                        us_round=med,
                        us_p90=p90,
                        rows=n * (1 + K),
                        us_row=med / (n * (1 + K)),
                    )
                )
    # the per-extra-column cost: slope of us/round against W at n = 4 users (B = 4: K = 1, 3, 7), per user
    print(
        f"load1 at start {load:.2f}; clock {args.clock}; reps {args.reps} x {args.repeat}; one thread; the model round is free (adapter-only)"
    )
    print(f"{'mode':5} {'B':>2} {'K':>2} {'W':>2} {'n':>2} {'us/round':>9} {'p90':>8} {'rows':>4} {'us/row':>7}")
    for c in cells:
        print(
            f"{c['mode']:5} {c['B']:>2} {c['K']:>2} {c['W']:>2} {c['n']:>2} {c['us_round']:9.1f} {c['us_p90']:8.1f} {c['rows']:>4} {c['us_row']:7.2f}"
        )
    summary = {}
    for mode in ("plain", "kf"):
        pts = [(c["W"], c["us_round"]) for c in cells if c["mode"] == mode and c["B"] == 4 and c["n"] == 4]
        W = np.array([p[0] for p in pts], dtype=float)
        U = np.array([p[1] for p in pts], dtype=float)
        slope, icpt = np.polyfit(W, U, 1)
        summary[mode] = dict(
            c_adapter_ms_per_extra_column=slope / 1e3, us_per_extra_verify_row=slope / 4, intercept_us=icpt
        )
        print(
            f"{mode:5} B=4 n=4: {icpt:.1f} us + {slope:.2f} us per extra column (c_adapter = {slope / 1e3:.4f} ms per extra column = {slope / 4:.2f} us per extra verify row; the plan's c unit is the column)"
        )
    if args.json:
        Path(args.json).write_text(json.dumps(dict(load1=load, cells=cells, summary=summary), indent=1))


def pytest_monkeypatch():
    import pytest

    return pytest.MonkeyPatch()


if __name__ == "__main__":
    main()
