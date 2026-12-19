# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Second trace of each aligned prompt chunk. It never enters the timed token path."""

import json
from collections import Counter
from time import perf_counter

import torch

from ..tt.roofline import VISITS, fpu_s, prefill_macs
from ..tt.wide.bounds import stage_bounds


def intervals(clock, labels, *, detail=None):
    """Difference each chip's 32-bit clock independently. A single op must take <3.18 s."""
    if tuple(clock.shape) != (4, len(labels), 8) or len(labels) < 2 or labels[0] != "begin":
        raise ValueError("Expected four traces, each starting with a begin record")
    t, index, signature = clock.long()[:, :, :3].unbind(-1)
    index = index & 0xFFFFFFFF
    t = t & 0xFFFFFFFF
    if (
        not (index == torch.arange(len(labels))).all()
        or not ((signature & 0xFFFFFFFF) == (t ^ index ^ 0x974D83AB)).all()
    ):
        raise ValueError("Incomplete clock records")
    delta = (t.diff(dim=1) % 2**32).double() / 1.35e6
    if not (delta > 0).all() or delta.max() > 3000:
        raise ValueError("Missing or ambiguous clock boundary")
    high, check = (clock.long()[:, :, 3:5] & 0xFFFFFFFF).unbind(-1)
    if not (check == (high ^ t ^ index ^ 0x4FA719CB)).all():
        raise ValueError("Incomplete full-width timestamps")
    wall = (high << 32) | t
    if not torch.equal(wall.diff(dim=1), t.diff(dim=1) % 2**32):
        raise ValueError("Clock span exceeds one low-word epoch")
    if detail is not None:
        detail.extend(delta.mean(0).tolist())
    parts = Counter()
    for name, ms in zip(labels[1:], delta.mean(0).tolist(), strict=True):
        parts[name] += ms
    return parts, float((delta.sum(1).max() - delta.sum(1).min()).item())


def bank_times(labels, visits, durations):
    """Sum stage clocks by six-visit bank, preserving the two attention types."""
    if len(labels) != len(visits) or len(durations) + 1 != len(labels):
        raise ValueError("A stage or visit is missing")
    result = [Counter() for _ in range(len(VISITS) // 6)]
    seen = set()
    for label, visit, ms in zip(labels[1:], visits[1:], durations, strict=True):
        if visit == -1 and label in ("marker", "other"):
            continue
        if not 0 <= visit < len(VISITS) or (visit, label) in seen:
            raise ValueError("Invalid visit or repeated stage")
        seen.add((visit, label))
        if label == "attention":
            label = "global" if VISITS[visit] % 6 == 5 else "sliding"
        result[visit // 6][label] += ms
    expected = {(v, key) for key in set(labels) - {"begin", "marker", "other"} for v in range(len(VISITS))}
    if seen != expected or not seen:
        raise ValueError("Different stage coverage across visits")
    return [{name: round(ms, 6) for name, ms in bank.items()} for bank in result]


class ChunkTrace:
    """Same page addresses and activation workspace as a captured dynamic prompt."""

    def __init__(self, prompt, decoder):
        import ttnn

        from ..tt.layer import buffer, kernel, workers
        from ..tt.tail import LOCAL
        from ..tt.wide.routes import allocate_records

        self.prompt = prompt
        self.decoder = decoder
        self.mesh = prompt.net.mesh
        self.width = prompt.workspace.rows
        self.records = allocate_records(self.mesh, self.width)
        self.logits = prompt.net.tail.allocate(1, LOCAL)
        self.labels = []
        self.visits = []
        self.handle = None
        self.clock = ttnn.allocate_tensor_on_device(
            ttnn.Shape([512, 8]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        cores, ranges = workers(1)

        def mark(visit, name):
            if len(self.labels) >= 512:
                raise ValueError("Out of clock rows")
            args = [(cores[0], [self.clock.buffer_address(), len(self.labels)])]
            k = kernel("../../tests/stage_clock.cpp", ranges, [self.clock], ttnn.WriterConfigDescriptor(), args)
            d = ttnn.ProgramDescriptor(kernels=[k], cbs=[buffer(ranges, 0, ttnn.uint32, 1)])
            # In-place update of one row, preserving the earlier timestamps.
            ttnn.generic_op([self.clock, self.clock], d)
            self.labels.append(name)
            self.visits.append(visit)

        self.mark = mark

    def run(self):
        self.labels.clear()
        self.visits.clear()
        self.mark(-1, "begin")
        self.mark(-1, "marker")
        self.prompt.run(project_last=False, exact=True, records=self.records, on_stage=self.mark)
        self.prompt.net.tail.project(self.prompt.final, 1, out=self.logits, last_indices=[self.width - 1])
        self.mark(-1, "other")

    def capture(self):
        import ttnn

        self.handle = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            self.run()
        finally:
            ttnn.end_trace_capture(self.mesh, self.handle)

    def close(self):
        import ttnn

        if self.handle is not None:
            ttnn.synchronize_device(self.mesh)
            ttnn.release_trace(self.mesh, self.handle)
            self.handle = None

    def check(self, reference, elapsed):
        import ttnn

        from ..tt.wide.routes import read_records

        start = self.prompt.start
        n = self.width
        assert self.prompt.valid == n and start % 128 == 0
        begin = perf_counter()
        ttnn.execute_trace(self.mesh, self.handle, cq_id=0, blocking=True)
        measured = 1000 * (perf_counter() - begin)
        torch.testing.assert_close(self.prompt.net.tail.to_host(self.logits), reference, rtol=0, atol=0)
        stamps = torch.stack(
            [ttnn.to_torch(t)[: len(self.labels)].view(torch.int32) for t in ttnn.get_device_tensors(self.clock)]
        )
        detail = []
        parts, spread = intervals(stamps, self.labels, detail=detail)
        banks = bank_times(self.labels, self.visits, detail)
        bank_total = sum(sum(group.values()) for group in banks)
        assert abs(bank_total - (parts.total() - parts["marker"] - parts["other"])) < 0.0001
        print("bank_ms", start, n, json.dumps(banks), flush=True)
        marker = parts.pop("marker")
        routes = read_records(self.records, n)
        unions = [layer.unique().numel() for layer in routes]
        variant = self.prompt.workspace.variant
        bounds = stage_bounds(
            n,
            start=start,
            unions=unions,
            scaled=self.prompt.net.scaled,
            paired_visits=self.decoder.paired_visits,
            float_ring=self.decoder.float_ring,
            byte_kv=self.decoder.byte_kv,
            expanded_prefix=self.decoder.expanded_prefix,
            low_wo="INKLING_LOW_WO" in variant,
            low_x="INK_MOE_LOW_X" in variant,
            fused_output="project_tp_conv" in parts,
        )
        assert set(parts) == set(bounds)
        assert (
            abs(sum(d["fpu"] for d in bounds.values()) - fpu_s(prefill_macs(n, start).total(), 1350, 4) * 1000) < 1e-7
        )
        assert self.labels.count("experts") == len(VISITS)
        print(
            "chunk_parts",
            start,
            n,
            "plain_ms",
            round(elapsed * 1000, 4),
            "observed_ms",
            round(measured, 4),
            "marker_ms",
            round(marker, 6),
            "rank_spread_ms",
            round(spread, 4),
            "stage_ms",
            {k: round(v, 6) for k, v in parts.items()},
            "unions",
            unions,
            "floors",
            bounds,
            flush=True,
        )
