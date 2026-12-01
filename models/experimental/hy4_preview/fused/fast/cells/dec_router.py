# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cell ``dec_router``: one chip of the decode MoE program in the serving form's options (the router on the chip):
the kernel-agent problem ``dec_router``'s cell (``fused/moe/tests/test_router_cell.py``, loaded from the server's
tree for its build options, routers, cases, launch and read-back).

Resident: the chip's share of the expert weights on the device (``random_share_weights``, seed 0: the same for the
build of record and the timing build), the two routers and the cases' rows on the host. The references are the SAVED
runs of the base kernels (``golden``: ``router_cell_<case>_<mask>.pt``: picks, BF16 weights, the partial).

The candidate's kernels (``fused/*/kernels/**``; the problem edits moe/kernels/hub_router.cpp, router_writer.cpp,
router_pick.hpp) come from its snapshot: the server's own modules build the program with their kernel paths pointed
at the snapshot (``core.KernelPaths``); the Python is the server's (immutable for the candidate).

    check   the build of record: every case (mixed, full, empty: the eye router; random: a random router) with the
            row masks 0xFF and 0x5A: status words empty; picks, weights and the partial against the saved run in
            every bit (3 comparisons a launch: 24)
    perf    the timing build (HY4_TIMING: the hub's words), case random, every row: compared; the program captured as
            one trace; ``singles`` blocking replays with the hub's words read after each (x sent, scores in, release
            sent: us after the hub's start); ``samples`` samples of ``replays`` replays: us a replay; compared again
    both    check, then perf
HY4_MOE_BOARD=1 is set for the request (the problem's commands set it). Metric: the median sample, us a replay.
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


class DecRouter:
    name = "dec_router"
    profile = "chip"
    kind = "path"
    bundle = (f"{FUSED}/*/kernels/**/*",)
    defaults = dict(
        cases="mixed,full,empty,random",
        samples=9,
        replays=200,
        singles=16,
        golden="/mnt/data/zni/hy4/kagent/dec_rt_golden",
    )
    ENV = {"HY4_MOE_BOARD": "1"}

    def __init__(self):
        saved = {k: os.environ.get(k) for k in self.ENV}
        os.environ.update(self.ENV)
        try:
            self.h = core.load_helper("hy4_fast_router_helper", f"{TREE}/{FUSED}/moe/tests/test_router_cell.py")
        finally:
            _env_back(saved)
        self.paths = core.KernelPaths(TREE)
        self.weights = None
        self.refs = {}

    @staticmethod
    def parse(opts: dict) -> dict:
        out = dict(DecRouter.defaults)
        out.update(opts)
        out["cases"] = [v for v in str(out["cases"]).split(",") if v]
        for key in ("samples", "replays", "singles"):
            out[key] = int(out[key])
        return out

    # ------------------------------------------------------------------------------------------ resident state
    def setup(self, session, opts):
        h, device = self.h, session.device
        self.paths.import_all()
        if self.weights is None:
            L = h.L
            gate, up, down = h.random_share_weights(h.SHARE, h.COUNT + 1)
            terms = lambda w: torch.cat((w[: h.COUNT], L.two_terms(w[h.COUNT :])), dim=0)  # noqa: E731
            w_gu = L.to_device_stream(device, L.gate_up_stream(terms(gate), terms(up), h.SHARE), host_round=True)
            w_dn = L.to_device_stream(device, L.down_stream(terms(down), h.SHARE), host_round=True)
            self.weights = (w_gu, w_dn)
            self.routers = h.routers()
            self.xs = {}

    def teardown(self):
        if self.weights is not None:
            for t in self.weights:
                ttnn.deallocate(t)
            self.weights = None

    def _ref(self, opts, name):
        if name not in self.refs:
            path = os.path.join(opts["golden"], f"{name}.pt")
            assert os.path.exists(path), f"{path}: no saved run of the base kernels"
            saved = torch.load(path)
            self.refs[name] = {
                "picks": core.Ref("picks", saved["ids"]),
                "weights": core.Ref("weights", saved["weights"]),
                "partial": core.Ref("partial", saved["out"]),
            }
        return self.refs[name]

    def _x(self, case):
        if case not in self.xs:
            self.xs[case] = self.h.case_x(case)
        return self.xs[case]

    # ------------------------------------------------------------------------------------------ a request
    def _op(self, device, timing):
        """The chip program as ``test_router_cell.build`` makes it, without the weights (they are resident)."""
        h = self.h
        return h.RoutedExperts(
            device,
            h.SHARE,
            router=True,
            num_experts=h.E,
            expert_base=h.BASE,
            expert_count=h.COUNT,
            n_plain=1,
            plain_id0=h.COUNT,
            plain_terms=2,
            router_candidates=True,
            mode="rect",
            down_per_bank=4,
            fidelity="p02",
            defines=[("HY4_TIMING", "1")] if timing else [],
            **h.moe_defaults(True),
        )

    def _compare(self, result, opts, tag, name, got):
        ref = self._ref(opts, name)
        result.check(core.compare(ref["picks"], got["ids"], tag))
        result.check(core.compare(ref["weights"], got["weights"], tag))
        result.check(core.compare(ref["partial"], got["out"], tag))

    def _check(self, session, opts, result):
        h, device = self.h, session.device
        w_gu, w_dn = self.weights
        t0 = time.perf_counter()
        op = self._op(device, timing=False)
        current, first = None, True
        try:
            for case in opts["cases"]:
                name = "random" if case == "random" else "eye"
                if name != current:
                    op.set_router(*self.routers[name])
                    current = name
                op.set_x(self._x(case))
                for mask in h.MASKS:
                    got = h.launch(device, op, w_gu, w_dn, mask)
                    if first:
                        result.build_s["record"] = time.perf_counter() - t0
                        first = False
                    if core.MOCK:
                        break
                    self._compare(result, opts, f"[{case}, mask {mask:#04x}]", f"router_cell_{case}_{mask:02x}", got)
        finally:
            op = got = None
            gc.collect()

    def _perf(self, session, opts, scope, result):
        h, device = self.h, session.device
        w_gu, w_dn = self.weights
        t0 = time.perf_counter()
        top = self._op(device, timing=True)
        try:
            top.set_router(*self.routers["random"])
            top.set_x(self._x("random"))
            got = h.launch(device, top, w_gu, w_dn, 0xFF)
            result.build_s["timing"] = time.perf_counter() - t0
            if core.MOCK:
                return []
            self._compare(result, opts, "[timing build, random, mask 0xff, first launch]", "router_cell_random_ff", got)
            tid, _ = scope.capture(lambda: top(w_gu, w_dn) and None)  # (the op's output is the op's)
            us = lambda cycles: (int(cycles) & 0xFFFFFFFF) * h.CYCLE_NS / 1e3  # noqa: E731
            hub, whole = [], []
            for _ in range(opts["singles"]):
                ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
                ttnn.synchronize_device(device)
                t = top.read_timing()
                hub.append([us(v) for v in t["hub"]])
                whole.append(us(t["hub"][2]) + max(us(c[3]) for cores in t["down"].values() for c in cores))
            times = []
            for _ in range(opts["samples"]):
                t1 = time.perf_counter()
                for _ in range(opts["replays"]):
                    ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(device)
                times.append(1e6 * (time.perf_counter() - t1) / opts["replays"])
            self._compare(
                result,
                opts,
                "[timing build, random, mask 0xff, after the replays]",
                "router_cell_random_ff",
                h.result(top),
            )
            if hub:
                med = statistics.median
                x_sent, scores, release = (med([one[i] for one in hub]) for i in range(3))
                result.extra["hub_us"] = dict(x_sent=x_sent, scores_in=scores, release_sent=release, whole=med(whole))
                result.note(
                    f"hub, us after its start (median of {len(hub)} single replays): x sent {x_sent:.2f}, scores in "
                    f"{scores:.2f}, release sent {release:.2f} (min {min(one[2] for one in hub):.2f}, max "
                    f"{max(one[2] for one in hub):.2f}); hub start to the last down core {med(whole):.2f}"
                )
            return times
        finally:
            for problem in scope.close():
                result.note(f"cleanup: {problem}")
            top = got = None
            gc.collect()

    def run(self, session, candidate, mode, opts, scope, result):
        other = self.paths.python_differs(candidate.root, [f"{TREE}/{FUSED}/moe/tests/test_router_cell.py"])
        assert not other, (
            f"{other}: the candidate's Python is not the server tree's; this cell builds the candidate's KERNELS with "
            "the server's Python (run the cold job, or have the server tree brought to the candidate's base)"
        )
        saved = {k: os.environ.get(k) for k in self.ENV}
        os.environ.update(self.ENV)
        moved = self.paths.point(candidate.snap)
        times = []
        try:
            if mode in ("check", "both"):
                self._check(session, opts, result)
            if mode in ("perf", "both"):
                times = self._perf(session, opts, scope, result)
        finally:
            late = self.paths.restore(candidate.snap)
            _env_back(saved)
            gc.collect()
        result.note(f"{moved} path globals of the server's modules on the snapshot")
        assert not late, f"{late} modules with kernel paths were imported during the build (ask again)"
        if times:
            result.times = dict(metric=statistics.median(times), samples=times, per={"chip": core.summary(times)})


def _env_back(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
