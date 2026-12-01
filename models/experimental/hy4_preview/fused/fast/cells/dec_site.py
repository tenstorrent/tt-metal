# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cell ``dec_site``: the decode iHC site pair on ONE chip (site A with its data fetched, then site B resident), unsplit
("plain") and split: the kernel-agent problem ``dec_site``'s cell (``fused/ihc_site/tests/test_site_cell.py``, loaded
from the server's tree for its inputs, ``Half``, the state it reads and its comparison).

The pair changes what it runs on (every pair post-mixes the streams once more), so nothing but the host inputs is
resident: a request builds the form's ``Half`` anew, as the cold test does, and frees it. The references are the SAVED
runs of the base kernels (``golden``: ``site_cell_<form>_n<N>.pt``, N = the pairs run so far): x, the streams, pre,
post, the RMS state in every bit, the status and gather words 0.

The site names its kernel RELATIVE to the working directory (``ihc_site/op.py``), so a request runs with the
candidate's snapshot as cwd and the program cache is cleared when it was built under another snapshot
(``kind = "cwd"``); the other kernel paths of the server's modules are pointed at the snapshot (``core.KernelPaths``).

    check   per form: the pair once, eager: the state against the saved run of 1 pair (5 comparisons a form)
    perf    that, then the pair captured as one trace, one blocking replay, ``samples`` samples of ``replays`` replays
            (us a replay), and the state against the saved run of that many pairs (9 x 100: 903)
    both    the same as perf
Metric: the median over the samples of the sum over the forms, us a pair. The cold cell's device has an 8 MB trace
region, the window's 32 MB.
"""

from __future__ import annotations

import gc
import os
import statistics
import time
from pathlib import Path

import torch

import ttnn

from .. import core

TREE = os.environ.get("HY4_KTREE") or str(Path(__file__).resolve().parents[6])
FUSED = "models/experimental/hy4_preview/fused"


class DecSite:
    name = "dec_site"
    profile = "chip"
    kind = "cwd"
    bundle = (f"{FUSED}/*/kernels/**/*",)
    defaults = dict(forms="plain,split", samples=9, replays=100, golden="/mnt/data/zni/hy4/kagent/dec_site_golden")

    def __init__(self):
        self.h = core.load_helper("hy4_fast_site_helper", f"{TREE}/{FUSED}/ihc_site/tests/test_site_cell.py")
        self.paths = core.KernelPaths(TREE)
        self.inputs = None
        self.refs = {}

    @staticmethod
    def parse(opts: dict) -> dict:
        out = dict(DecSite.defaults)
        out.update(opts)
        out["forms"] = [v for v in str(out["forms"]).split(",") if v]
        for key in ("samples", "replays"):
            out[key] = int(out[key])
        return out

    def setup(self, session, opts):
        h = self.h
        self.paths.import_all()
        if self.inputs is None:
            cfg = h.IHCConfig()
            weights, gammas = h._weights("random", cfg)
            x, f = h._inputs(cfg, h.T, seed=0)
            f = (
                (f * 1e-3).to(torch.bfloat16).float()
            )  # (the cold test's: small, so the replayed post-mixes stay finite)
            self.inputs = (cfg, weights, gammas, x, f)

    def teardown(self):
        self.inputs = None

    def _compare(self, result, opts, tag, name, state):
        h = self.h
        if name not in self.refs:
            path = os.path.join(opts["golden"], f"{name}.pt")
            assert os.path.exists(path), f"{path}: no saved run of the base kernels (the request's samples x replays?)"
            saved = torch.load(path)
            self.refs[name] = {k: saved[k] for k in h.TENSORS}
        words = (int(state["status"]), int(state["gather"]))
        ok = words == (0, 0)
        result.check(
            dict(
                name="status words",
                tag=tag,
                equal=ok,
                n=0 if ok else 1,
                of=1,
                line=f"{tag} status {words[0]:#x} gather {words[1]:#x}",
            )
        )
        for k in h.TENSORS:
            ref, got = self.refs[name][k], state[k].detach()
            same_form = ref.dtype == got.dtype and ref.shape == got.shape
            n = int((h._bits(ref) != h._bits(got)).sum()) if same_form else int(ref.numel())
            line = f"{tag} {k}: {n} of {ref.numel()} values differ in a bit from the saved run's"
            if not same_form:
                line += f" (dtype / shape {got.dtype} {list(got.shape)}, saved {ref.dtype} {list(ref.shape)})"
            result.check(dict(name=k, tag=tag, equal=n == 0, n=n, of=int(ref.numel()), line=line))

    def _form(self, session, name, opts, timed, scope, result):
        h, device = self.h, session.device
        cfg, weights, gammas, x, f = self.inputs
        split = name == "split"
        half = d_f = None
        try:
            t0 = time.perf_counter()
            half = h.Half(device, cfg, h.K, split, x, gammas, weights)
            d_f = half.site.rows_to_device(f, ttnn.bfloat16)
            h._run(*half.site.program(half.d_x, params=h.SiteRef(half.table, 1), y=half.d_y, norm_out=half.norm))

            def pair():
                half.run(0, d_f)
                half.run(1, d_f, resident=True)

            pair()
            ttnn.synchronize_device(device)
            result.build_s[name] = time.perf_counter() - t0
            if core.MOCK:
                return []
            pairs = 1
            self._compare(
                result, opts, f"[{name}, {pairs} pair]", f"site_cell_{name}_n{pairs}", half.state(h.T, split=split)
            )
            if not timed:
                return []
            tid, _ = scope.capture(pair)
            pairs += 1
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            ttnn.synchronize_device(device)
            pairs += 1
            times = []
            for _ in range(opts["samples"]):
                t1 = time.perf_counter()
                for _ in range(opts["replays"]):
                    ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(device)
                times.append(1e6 * (time.perf_counter() - t1) / opts["replays"])
                pairs += opts["replays"]
            for problem in scope.close():
                result.note(f"cleanup: {problem}")
            self._compare(
                result, opts, f"[{name}, {pairs} pairs]", f"site_cell_{name}_n{pairs}", half.state(h.T, split=split)
            )
            result.note(
                f"[{name}] the pair A (fetched), B (resident) as a trace, us a replay ({opts['samples']} samples of "
                f"{opts['replays']} replays): min {min(times):.2f}, median {statistics.median(times):.2f}, max {max(times):.2f}"
            )
            return times
        finally:
            for problem in scope.close():
                result.note(f"cleanup: {problem}")
            half = d_f = pair = None
            gc.collect()

    def run(self, session, candidate, mode, opts, scope, result):
        timed = mode in ("perf", "both")
        other = self.paths.python_differs(candidate.root, [f"{TREE}/{FUSED}/ihc_site/tests/test_site_cell.py"])
        assert not other, (
            f"{other}: the candidate's Python is not the server tree's; this cell builds the candidate's KERNELS with "
            "the server's Python (run the cold job, or have the server tree brought to the candidate's base)"
        )
        moved = self.paths.point(candidate.snap)
        per_form = []
        try:
            for name in opts["forms"]:
                per_form.append(self._form(session, name, opts, timed, scope, result))
        finally:
            late = self.paths.restore(candidate.snap)
            gc.collect()
        result.note(f"{moved} path globals of the server's modules on the snapshot")
        assert not late, f"{late} modules with kernel paths were imported during the build (ask again)"
        if timed and per_form and all(per_form):
            sums = [sum(sample) for sample in zip(*per_form)]
            result.times = dict(
                metric=statistics.median(sums),
                samples=sums,
                per={name: core.summary(t) for name, t in zip(opts["forms"], per_form)},
            )
