# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure model programs in order, on the same inputs as the normal trace."""

import json
from collections import defaultdict
from unittest.mock import patch

import torch

import ttnn

from .layer import KERNELS
from .model import host_tensor


class Timeline:
    def __init__(self, m, mhz):
        self.mesh = m.mesh
        self.mhz = mhz
        self.kinds = [layer["mode"] for layer in m.layers]
        self.records = ttnn.to_device(host_tensor(self.mesh, torch.zeros((192, 32), dtype=torch.int32)), self.mesh)
        self.op = ttnn.generic_op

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

    def warmup(self):
        self.index = 0
        self.tick()
        ttnn.synchronize_device(self.mesh)

    def programs(self, prompt):
        for i, kind in enumerate(self.kinds):
            stages = ["decode"]
            if prompt:
                stages = ["expert", "reduce"] if kind == "MOE" else ["input", "mixer", "output"]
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
                run()
            assert self.index == len(list(self.programs(prompt))) + 1
            for _ in range(16):
                self.tick()
        finally:
            ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
        return trace

    def report(self, batch, context, length=0):
        events = list(self.programs(bool(length)))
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
        group = m.prompt.bulk if size == 1024 else m.prompt.wide
        group.inputs(tokens, start, 0, restore=restore)
        ttnn.execute_trace(self.mesh, m.traces["timed", size], cq_id=0, blocking=True)
        torch.testing.assert_close(m.read(32)[-1], expected, rtol=0, atol=0)
        self.report(1, start, size)
