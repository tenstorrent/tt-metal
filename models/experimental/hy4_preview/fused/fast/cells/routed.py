# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cell ``routed``: the routed-expert op of a SLICED MoE layer (``unified_routed_expert_moe`` on the 64 per-expert
views of a chip's 1/8 slices) on ONE chip: the kernel-agent problem ``pf_ure``'s cell
(``tests/hy4/test_hy4_routed_cell.py``, loaded from the server's tree for its weights, cases and row extraction).

The op's factory is host C++ and names its kernels RELATIVE to the working directory, so a request runs with the
candidate's root as cwd (as a cold job of a kernel-agent slot does) and the program cache is cleared whenever the
cached program was built from another root or another content (``kind = "cwd"``).

Resident: the 64 slices' weights (BFP4, 170 MB packed; ``inputs`` names the directory of the packed files) and, a
token count S, the dispatch buffer, counts and regions of case "A" or "B" (seeds S + 1 and 3 S + 7) in the same
device tensors. The references are SAVED runs of the base kernels (``golden``: ``routed_cell_S<S>_<a|b>.pt``, the
output rows of the pairs as bf16 with their SHA-256); the rows that pad a region are not compared (they depend on
what the core's L1 held: the ka line's finding).

A request, for every token count: the op eager on the case the tensors hold, compared; the op captured as a trace,
``samples`` samples of ``replays`` replays (mode ``check``: one replay, no time), compared; the OTHER case written by
the host into the same tensors, one more replay, compared with that case's saved run. Metric: the median over the
samples of the sum over the token counts, us a replay.
"""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn

from .. import core

TESTS = (
    Path(os.environ.get("HY4_KTREE") or Path(__file__).resolve().parents[6]) / "models/demos/deepseek_v3_d_p/tests/hy4"
)
KERNELS = "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/kernels"


class Routed:
    name = "routed"
    profile = "chip"
    kind = "cwd"
    bundle = (KERNELS + "/**/*.cpp", KERNELS + "/**/*.hpp", KERNELS + "/**/*.h")
    defaults = dict(
        tokens="1024,4096",
        samples=9,
        replays=20,
        golden="/mnt/data/zni/hy4/kagent/pf_ure_golden",
        inputs="/mnt/data/zni/hy4/kagent/pf_ure_inputs",
    )

    def __init__(self):
        self.h = core.load_helper("hy4_fast_routed_helper", str(TESTS / "test_hy4_routed_cell.py"))
        self.sizes = {}
        self.weights = None

    # ------------------------------------------------------------------------------------------ resident state
    def _host(self, case):
        h = self.h
        return [
            h._rm(case["buffer"], ttnn.bfloat16),
            h._rm(h._u32(case["counts"]), ttnn.uint32),
            h._rm(h._u32(case["regions"]), ttnn.uint32),
        ]

    def _golden(self, opts, S, which):
        path = os.path.join(opts["golden"], f"routed_cell_S{S}_{which.lower()}.pt")
        assert os.path.exists(path), f"{path}: no saved run of the base kernels"
        saved = torch.load(path)
        ref = core.Ref(f"the rows of the pairs, case {which}", saved["y"])
        assert ref.sha == saved["sha"], f"{path}: the saved rows do not have the saved SHA-256"
        return ref

    def setup(self, session, opts):
        device, h = session.device, self.h
        if self.weights is None:
            t0 = time.perf_counter()
            h.CACHE = opts["inputs"]  # (the helper reads its module global; read-only use: the files exist)
            hosts = h.host_weights()
            shared = h.SharedExpertTensors(
                *[ttnn.to_device(host, device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for host in hosts],
                routed=h.LOCAL,
            )
            local_ids = h._rm(torch.arange(h.LOCAL).to(torch.int32), ttnn.uint32, device)
            self.weights = SimpleNamespace(
                shared=shared, views=shared.views(h.H), local_ids=local_ids, setup_s=time.perf_counter() - t0
            )
        for S in opts["tokens"]:
            if S in self.sizes:
                continue
            t0 = time.perf_counter()
            cases = {"A": h.host_case(S, seed=S + 1), "B": h.host_case(S, seed=3 * S + 7)}
            s = SimpleNamespace(S=S, cur="A", cases=cases, cap=cases["A"]["cap"])
            s.host = {k: self._host(c) for k, c in cases.items()}
            for c in cases.values():
                del c["buffer"]  # (the float copy: 4 bytes a value; the packed host tensor stays)
            s.buffer, s.counts, s.regions = (
                ttnn.to_device(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in s.host["A"]
            )
            s.want = None if core.MOCK else {k: self._golden(opts, S, k) for k in cases}
            s.setup_s = time.perf_counter() - t0
            self.sizes[S] = s

    def teardown(self):
        for s in self.sizes.values():
            for t in (s.buffer, s.counts, s.regions):
                ttnn.deallocate(t)
        self.sizes.clear()
        if self.weights is not None:
            w = self.weights
            for t in (w.local_ids, w.shared.gate_up, w.shared.down):
                ttnn.deallocate(t)
            self.weights = None

    def _put(self, s, which):
        if s.cur != which:
            for host, dev in zip(s.host[which], (s.buffer, s.counts, s.regions)):
                ttnn.copy_host_to_device_tensor(host, dev)
            s.cur = which

    # ------------------------------------------------------------------------------------------ a request
    def _op(self, session, candidate, s):
        """The program under test on the resident tensors of a token count, as a callable."""
        h, w = self.h, self.weights
        g_views, u_views, d_views = w.views

        def op():
            return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
                s.buffer,
                s.regions,
                s.counts,
                w.local_ids,
                g_views,
                u_views,
                d_views,
                max_dispatched_tokens_per_expert=min(s.S, s.cap),
                compute_kernel_config=h.COMPUTE_KERNEL_CONFIG_LOFI,
                activation=ttnn.RoutedExpertActivation.ClampedSiluGlu,
            )

        return op

    def _one(self, session, candidate, s, scope, result, samples, replays):
        device, h = session.device, self.h
        label = f"[{s.S} tokens, buffer {s.cap} rows]"
        self._put(s, "A")  # (the cold cell runs and times case A first, always: the cases' times differ)
        op = self._op(session, candidate, s)

        def rows(y, which):
            return h._rows(device, y, s.cases[which])

        t0 = time.perf_counter()
        y = scope.keep(op())
        ttnn.synchronize_device(device)
        result.build_s[f"{s.S}"] = time.perf_counter() - t0
        if core.MOCK:
            ttnn.deallocate(ttnn.untilize(y, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            return []
        result.check(core.compare(s.want[s.cur], rows(y, s.cur), f"{label} eager"))
        ttnn.deallocate(y)
        tid, y = scope.capture(op)
        times = core.samples_us(device, tid, samples, replays) if samples and replays else []
        if not times:
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            ttnn.synchronize_device(device)
        n = 1 + len(times) * replays
        result.check(core.compare(s.want[s.cur], rows(y, s.cur), f"{label} replay {n}"))
        other = "B" if s.cur == "A" else "A"
        self._put(s, other)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(device)
        result.check(core.compare(s.want[other], rows(y, other), f"{label} one replay on the other case"))
        if times:
            result.note(
                f"{label} the op as a trace, us a replay ({samples} samples of {replays} replays): "
                f"min {min(times):.1f}, median {statistics.median(times):.1f}, max {max(times):.1f}"
            )
        return times

    def run(self, session, candidate, mode, opts, scope, result):
        timed = mode in ("perf", "both")
        per_size = []
        for S in opts["tokens"]:
            per_size.append(
                self._one(
                    session, candidate, self.sizes[S], scope, result, opts["samples"] if timed else 0, opts["replays"]
                )
            )
            for problem in scope.close():
                result.note(f"[{S} tokens] cleanup: {problem}")
        if timed and per_size and all(per_size):
            sums = [sum(sample) for sample in zip(*per_size)]
            result.times = dict(
                metric=statistics.median(sums),
                samples=sums,
                per={str(S): core.summary(t) for S, t in zip(opts["tokens"], per_size)},
            )

    @staticmethod
    def parse(opts: dict) -> dict:
        out = dict(Routed.defaults)
        out.update(opts)
        tokens = out["tokens"]
        out["tokens"] = [int(v) for v in (tokens.split(",") if isinstance(tokens, str) else tokens) if str(v)]
        for key in ("samples", "replays"):
            out[key] = int(out[key])
        assert out["tokens"], "no token count"
        return out


class Unit(Routed):
    """Cell ``unit``: the UNIT program of the sliced routed experts (``TtSlicedRoutedExperts.routed_unit``: one program
    of the module, kernels/unit_*.cpp; the cold cell with HY4_PF_CELL_OP=unit) on the SAME resident inputs and against
    the SAME saved runs as ``routed``: its rows of the pairs are the op's. The candidate's ``shared_experts.py`` is
    loaded from its snapshot, so its kernels are the snapshot's by absolute path (``kind = "path"``). HY4_UNIT_M /
    HY4_UNIT_P / HY4_UNIT_SPLIT are read by the module from the WINDOW's environment (unset: its defaults)."""

    name = "unit"
    kind = "path"
    MODULE = "models/demos/deepseek_v3_d_p/tt/hy4/shared_experts.py"
    bundle = (
        MODULE,
        "models/demos/deepseek_v3_d_p/tt/hy4/kernels/unit_*.cpp",
        "models/demos/deepseek_v3_d_p/tt/hy4/kernels/*.h",
        "models/demos/deepseek_v3_d_p/tt/hy4/kernels/*.hpp",
    )

    def _op(self, session, candidate, s):
        h, w, device = self.h, self.weights, session.device
        cls = candidate.module(self.MODULE).TtSlicedRoutedExperts
        unit = object.__new__(cls)
        unit.mesh_device, unit.shared, unit.local, unit.emb_dim, unit.tokens = device, w.shared, h.LOCAL, h.H, s.S
        unit.num_routed_experts, unit.cap, unit.local_ids = h.E, s.cap, w.local_ids
        grid = device.compute_with_storage_grid_size()
        unit.grid = (grid.x, grid.y)
        return lambda: unit.routed_unit(s.buffer, s.regions, s.counts)
