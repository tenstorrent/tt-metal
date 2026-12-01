# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cell ``sliced``: the chip-local programs AROUND the routed-expert op of a sliced MoE layer (row index, untilize +
row gather "xg", untilize of the rows in use, the row-indexed weighted sum) on ONE chip as one trace: the kernel-agent
problem ``pf_sl``'s cell (``tests/hy4/test_hy4_sliced_cell.py``, loaded from the server's tree for its cases).

Resident a token count S: the two cases' host tensors (seeds S + 2 and 5 S + 3), the seven device tensors holding one
of them, the mask and the local ids, and per case the references: the host's row index, x's rows, the STOCK untilize
of the stand-in y (run once at the setup), the saved run of the weighted sum (``golden``:
``sliced_cell_S<S>_<a|b>.pt``). The candidate's ``shared_experts.py`` is loaded from its snapshot (its three
generic_op programs name the snapshot's kernels); ``post_combine_reduce`` is a stock op whose kernels resolve through
the working directory = the snapshot (``kind = "cwd"``).

The checks are the cold test's own, with its own measure: the row index entry by entry, the gathered rows and the
untilized rows by rows that differ from the reference (value comparison, as the test does), the weighted sum in every
bit with its SHA-256. A request, a token count: eager on the case the tensors hold, checked; the four programs
captured as ONE trace, ``samples`` samples of ``replays`` replays (mode ``check``: one replay), checked; the OTHER
case written by the host into the same tensors, one replay, checked. Metric: the median over the samples of the sum
over the token counts, us a replay.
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
HY4 = "models/demos/deepseek_v3_d_p/tt/hy4"
PCR = "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/post_combine_reduce/device/kernels"


class Sliced:
    name = "sliced"
    profile = "chip"
    kind = "cwd"
    MODULE = f"{HY4}/shared_experts.py"
    bundle = (
        MODULE,
        f"{HY4}/kernels/shared_*.cpp",
        f"{HY4}/kernels/used_untilize_*.cpp",
        f"{HY4}/kernels/*.h",
        f"{HY4}/kernels/*.hpp",
        f"{PCR}/*",
    )
    defaults = dict(tokens="1024,4096", samples=9, replays=50, golden="/mnt/data/zni/hy4/kagent/pf_sl_golden")

    def __init__(self):
        self.h = core.load_helper("hy4_fast_sliced_helper", str(TESTS / "test_hy4_sliced_cell.py"))
        self.sizes = {}

    # ------------------------------------------------------------------------------------------ resident state
    def _refs(self, device, s, which, opts):
        """What the cold test compares a case with."""
        h, case = self.h, s.cases[which]
        S, cap = s.S, s.cap
        local = case["index"] < cap
        tok = torch.arange(S)[:, None].expand(S, h.K)
        ref = SimpleNamespace(
            index=case["index"], local=local, want_x=case["x"].float()[tok[local]], rows=case["rows"], want_y=None
        )
        if not core.MOCK:
            y_stock = ttnn.untilize(s.dev[4], memory_config=h.DRAM)  # (the stock untilize of the case's y)
            ref.want_y = ttnn.to_torch(y_stock).float().reshape(cap, h.H)[case["rows"]]
            ttnn.deallocate(y_stock)
            path = os.path.join(opts["golden"], f"sliced_cell_S{S}_{which.lower()}.pt")
            assert os.path.exists(path), f"{path}: no saved run of the base kernels"
            saved = torch.load(path)
            ref.part = core.Ref(f"weighted sum, case {which}", saved["part"])
            assert ref.part.sha == saved["sha"], f"{path}: the saved tensor does not have the saved SHA-256"
        return ref

    def _put(self, s, which):
        if s.cur != which:
            for host, dev in zip(s.host[which], s.dev):
                ttnn.copy_host_to_device_tensor(host, dev)
            s.cur = which

    def setup(self, session, opts):
        device, h = session.device, self.h
        for S in opts["tokens"]:
            if S in self.sizes:
                continue
            t0 = time.perf_counter()
            cases = {"A": h.host_case(S, seed=S + 2), "B": h.host_case(S, seed=5 * S + 3)}
            assert cases["A"]["cap"] == cases["B"]["cap"]
            s = SimpleNamespace(S=S, cur="A", cases=cases, cap=cases["A"]["cap"])
            s.host = {k: h._host_tensors(c) for k, c in cases.items()}
            s.dev = [ttnn.to_device(t, device, memory_config=h.DRAM) for t in s.host["A"]]
            s.mask = h._rm(cases["A"]["mask"], ttnn.int32, device)
            s.local_ids = h._rm(torch.arange(h.LOCAL).to(torch.int32), ttnn.uint32, device)
            s.refs = {"A": self._refs(device, s, "A", opts)}
            self._put(s, "B")
            s.refs["B"] = self._refs(device, s, "B", opts)
            for c in cases.values():  # (kept by the references and the host tensors; the rest is not needed again)
                for key in ("y", "picks", "w", "per_chunk"):
                    c.pop(key, None)
            s.setup_s = time.perf_counter() - t0
            self.sizes[S] = s

    def teardown(self):
        for s in self.sizes.values():
            for t in list(s.dev) + [s.mask, s.local_ids]:
                ttnn.deallocate(t)
        self.sizes.clear()

    # ------------------------------------------------------------------------------------------ a request
    def _checks(self, device, s, result, tag, which, outs):
        h, ref, S, cap = self.h, s.refs[which], s.S, s.cap
        row_index, buffer, y_rm, part = outs
        label = f"[{S} tokens, buffer {cap} rows] {tag}, case {which}:"
        got_index = ttnn.to_torch(row_index).reshape(S, h.K).long()
        wrong = int((got_index != ref.index).sum())
        got_buffer = ttnn.to_torch(buffer).float().reshape(cap, h.H)
        bad_x = int((got_buffer[ref.index[ref.local]] != ref.want_x).any(dim=1).sum())
        got_y = ttnn.to_torch(y_rm).float().reshape(cap, h.H)[ref.rows]
        bad_y = int((got_y != ref.want_y).any(dim=1).sum())
        got_part = ttnn.to_torch(part).float().reshape(S, h.H)
        as_bf16 = got_part.to(torch.bfloat16).contiguous()
        assert torch.equal(as_bf16.float(), got_part), "the weighted sum is not a bf16 tensor"
        for name, n, of, unit in (
            ("row index", wrong, S * h.K, "entries differ from the host's"),
            ("row gather", bad_x, int(ref.local.sum()), "rows differ from x's"),
            ("untilize", bad_y, int(ref.rows.sum()), "rows differ from the stock untilize's"),
        ):
            result.check(dict(name=name, tag=tag, equal=n == 0, n=n, of=of, line=f"{label} {name} {n} of {of} {unit}"))
        result.check(core.compare(ref.part, as_bf16, f"[{S} tokens, buffer {cap} rows] {tag}"))

    def _one(self, session, candidate, s, scope, result, samples, replays):
        device, h = session.device, self.h
        self._put(s, "A")  # (the cold cell runs and times case A first, always: the cases' times differ)
        op = object.__new__(candidate.module(self.MODULE).TtSlicedRoutedExperts)
        op.mesh_device, op.sp, op.local, op.topk, op.chunk, op.tokens, op.emb_dim = (
            device,
            h.SP,
            h.LOCAL,
            h.K,
            s.S // h.SP,
            s.S,
            h.H,
        )
        op.num_routed_experts, op.cap = h.E, s.cap
        op.trims = frozenset({"out", "skip", "xg"})
        grid = device.compute_with_storage_grid_size()
        op.grid = (grid.x, grid.y)
        op.local_ids = s.local_ids
        idx_rm, w_rm, offsets, x_tiles, y, counts, regions = s.dev

        def site():
            row_index = op.row_index(idx_rm, offsets)
            buffer = op.untilize_gather_rows(x_tiles, row_index)
            y_rm = op.untilize_used(y, counts, regions)
            part = ttnn.experimental.deepseek_prefill.post_combine_reduce(
                y_rm,
                w_rm,
                idx_rm,
                s.mask,
                expert_dim=3,
                combine_row_index=row_index,
                skip_row=op.cap,
                output_memory_config=h.DRAM,
            )
            return row_index, buffer, y_rm, part

        t0 = time.perf_counter()
        outs = scope.keep(site())
        ttnn.synchronize_device(device)
        result.build_s[f"{s.S}"] = time.perf_counter() - t0
        if core.MOCK:
            return []
        self._checks(device, s, result, "eager", s.cur, outs)
        for t in outs:
            ttnn.deallocate(t)
        tid, outs = scope.capture(site)
        times = core.samples_us(device, tid, samples, replays) if samples and replays else []
        if not times:
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            ttnn.synchronize_device(device)
        self._checks(device, s, result, f"replay {1 + len(times) * replays}", s.cur, outs)
        other = "B" if s.cur == "A" else "A"
        self._put(s, other)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(device)
        self._checks(device, s, result, "one replay on the other case", other, outs)
        if times:
            result.note(
                f"[{s.S} tokens] the four programs as ONE trace, us a replay ({samples} samples of {replays} "
                f"replays): min {min(times):.1f}, median {statistics.median(times):.1f}, max {max(times):.1f}"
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
        out = dict(Sliced.defaults)
        out.update(opts)
        tokens = out["tokens"]
        out["tokens"] = [int(v) for v in (tokens.split(",") if isinstance(tokens, str) else tokens) if str(v)]
        for key in ("samples", "replays"):
            out[key] = int(out[key])
        assert out["tokens"], "no token count"
        return out
