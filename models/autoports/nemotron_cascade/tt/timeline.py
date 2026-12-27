# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure model programs in order, on the same inputs as the normal trace."""

import json
from collections import defaultdict
from unittest.mock import patch

import torch

import ttnn

from . import model as model_module
from . import prompt as prompt_module
from .layer import KERNELS
from .model import host_tensor


class Timeline:
    def __init__(self, m, mhz, *, detail=False):
        self.mesh = m.mesh
        self.folded = m.folded is not None
        self.fused_lengths = set()
        self.mhz = mhz
        self.kinds = [layer["mode"] for layer in m.layers]
        self.records = ttnn.to_device(host_tensor(self.mesh, torch.zeros((192, 32), dtype=torch.int32)), self.mesh)
        self.op = ttnn.generic_op
        self.expert_clocks = [
            ttnn.to_device(host_tensor(self.mesh, torch.zeros((100, 32), dtype=torch.int32)), self.mesh)
            for k in self.kinds
            if k == "MOE"
        ]

        self.decode_clocks = []
        if detail:
            self.decode_clocks = [
                ttnn.to_device(host_tensor(self.mesh, torch.zeros((100, 32), dtype=torch.int32)), self.mesh)
                for _ in range(len(self.kinds) + 1)
            ]

    def decode_markers(self, forward):
        if not self.decode_clocks:
            return forward()
        stamps = iter(self.decode_clocks)
        original = model_module.run

        def measure(*args, **kwargs):
            return original(*args, timing=next(stamps), **kwargs)

        with patch.object(model_module, "run", measure):
            forward()
        assert next(stamps, None) is None

    def decode_report(self, batch, context):
        # Relative wall-clock readings are comparable on one chip. Take the
        # final worker at each milestone, then average intervals over chips.
        # Projection and DRAM reads may overlap earlier writer intervals.
        stages = {
            "MOE": [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 8, 9],
            "ATTENTION": [0, 1, 2, 3, 4, 7, 5, 6, 8, 9],
            "MAMBA": [0, 1, 2, 3, 4, 7, 5, 6, 8, 9],
            "head": [0, 1, 2, 9],
        }
        records = defaultdict(list)
        for kind, data in zip([*self.kinds, "head"], self.decode_clocks, strict=True):
            stamps = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(data)])
            clocks = stamps[:, : 64 if kind == "head" else 84, stages[kind]]
            rel = (clocks - clocks[:, :1, :1] + 2**31) % 2**32 - 2**31
            intervals = rel.amax(dim=1).diff(dim=1)
            assert (intervals >= 0).all(), (kind, intervals)
            records[kind].append(intervals.double().mean(dim=0))
        us = {kind: (torch.stack(rows).sum(0) / self.mhz).tolist() for kind, rows in records.items()}
        print(json.dumps(dict(context=context, batch=batch, writer_us=us, milestones=stages)), flush=True)

    def tick(self):
        core = ttnn.CoreCoord(0, 0)
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [self.records.buffer_address(), self.index]
        self.index += 1
        fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=128)
        cb = ttnn.CBDescriptor(total_size=128, core_ranges=grid, format_descriptors=[fmt])
        cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "timeline.cpp"), core_ranges=grid, runtime_args=rt, config=cfg
        )
        self.op([self.records, self.records], ttnn.ProgramDescriptor(cbs=[cb], kernels=[kernel]))

    def with_expert_counts(self, forward):
        stamps = iter(self.expert_clocks)
        original = prompt_module.run

        def measure(*args, **kwargs):
            if kwargs.get("prompt_groups"):
                kwargs["timing"] = next(stamps)
            return original(*args, **kwargs)

        with patch.object(prompt_module, "run", measure):
            forward()
        assert next(stamps, None) is None

    def warmup(self, model, suffixes=False):
        extra = model.prompt.intermediate if suffixes else ()
        for p in (model.prompt.bulk, model.prompt.wide, *extra):
            if p.fused_tp:
                self.fused_lengths.add(p.length)
            self.with_expert_counts(p.warmup)
            if p.length == 128 and p.isolated and suffixes:
                self.with_expert_counts(lambda group=p: group.forward(True, partial=True, continuation=True))
                ttnn.synchronize_device(self.mesh)
        self.index = 0
        self.tick()
        ttnn.synchronize_device(self.mesh)

    def programs(self, prompt):
        for i, kind in enumerate(self.kinds):
            stages = ["decode"]
            if prompt:
                if kind == "MOE":
                    stages = ["expert_tp"] if prompt in self.fused_lengths else ["expert", "reduce"]
                else:
                    stages = ["mixer", "output"] if i == 0 and self.folded else ["input", "mixer", "output"]
            for stage in stages:
                yield i, kind + "." + stage
        yield len(self.kinds), "vocabulary"

    def capture(self, run, prompt):
        def timed(*args, **kwargs):
            result = self.op(*args, **kwargs)
            self.tick()
            return result

        ttnn.synchronize_device(self.mesh)
        self.index = 0
        trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            self.tick()
            with patch.object(ttnn, "generic_op", timed):
                if prompt:
                    self.with_expert_counts(run)
                else:
                    self.decode_markers(run)
            assert self.index == len(list(self.programs(prompt))) + 1
            for _ in range(16):
                self.tick()
        finally:
            ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
        return trace

    def report(self, batch, context, length=0, *, collect=False):
        if not length and self.decode_clocks:
            self.decode_report(batch, context)
        events = list(self.programs(length))
        end = len(events)
        clocks = torch.stack([ttnn.to_torch(t)[: end + 17, 0].long() for t in ttnn.get_device_tensors(self.records)])
        intervals = clocks.diff(dim=-1) % 2**32
        overhead = intervals[:, end:].median(dim=-1).values
        assert (overhead > 0).all() and (intervals > 0).all()
        raw = intervals[:, :end]
        costs = ((raw - overhead[:, None]).double().mean(0) / self.mhz).tolist()
        parts = defaultdict(float)
        layers = defaultdict(float)
        for (i, stage), cost in zip(events, costs):
            parts[stage] += cost
            layers[i] += cost
        if collect:
            return dict(parts), (overhead / self.mhz).tolist()
        print(
            json.dumps(
                dict(
                    timeline_us=parts,
                    layers_us=list(layers.values()),
                    raw_us=(raw.sum(dim=1) / self.mhz).tolist(),
                    dispatch_us=(overhead / self.mhz).tolist(),
                    batch=batch,
                    context=context,
                    length=length,
                )
            ),
            flush=True,
        )

    def prompt(self, m, tokens, start, restore, expected):
        size = len(tokens)
        group = next(g for g in (m.prompt.bulk, m.prompt.wide, *m.prompt.intermediate) if g.length == size)
        continuation = size == 128 and start > 0 and group.isolated
        group.inputs(tokens, start, 0, restore=restore, continuation=continuation)
        key = "timed_continuation" if continuation else "timed"
        ttnn.execute_trace(self.mesh, m.traces[key, size], cq_id=0, blocking=True)
        torch.testing.assert_close(m.read(32)[-1], expected, rtol=0, atol=0)
        self.report(1, start, size)
        ids = []
        slices = []
        up_slices = []
        down_slices = []
        totals = []
        for data in self.expert_clocks:
            ranks = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(data)])
            # T256 and up have one independent tile per record. T128 shares
            # token rows and records the number of slices separately.
            count = 20 if size > 128 else 21
            for key in (count, 22, 23, 24):
                assert ranks[:, 0, key].unique().numel() == 1
            ids.append(int(ranks[0, 0, 22]))
            slices.append(int(ranks[0, 0, count]))
            up_slices.append(int(ranks[0, 0, 24]))
            down_slices.append(int(ranks[0, 0, 23]))
            totals.append((ranks[:, :84, 1:6] - ranks[:, :84, :5]) % 2**32)
        assert all(6 <= n <= 128 and w >= n + 2 for n, w in zip(ids, slices))
        assert all(u + 2 <= d <= n for u, d, n in zip(ids, down_slices, slices, strict=True))
        assert all(u + 2 <= a <= n for u, a, n in zip(ids, up_slices, slices, strict=True))
        cyc = torch.stack(totals).flatten(1, 2).median(1).values.sum(0)
        record = dict(
            context=start,
            continuation=continuation,
            length=size,
            experts=ids,
            slices=slices,
            up_slices=up_slices,
            down_slices=down_slices,
            stages_us=(cyc / self.mhz).tolist(),
        )
        print(json.dumps(record), flush=True)
        return record
