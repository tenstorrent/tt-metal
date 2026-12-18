# SPDX-License-Identifier: Apache-2.0
"""Prepare shared activation strips on unused DSA input projection workers."""

from pathlib import Path

import ttnn

from ...dense import BF16, coords
from ...gdp.prefill_op import cb, core_set


class Strips:
    def __init__(self, pair, raw, norm):
        self.mesh = mesh = pair.mesh
        size = mesh.compute_with_storage_grid_size()
        used = {(c.x, c.y) for c in raw + norm + pair.workers}
        assert len(used) == 88 and len(raw) == len(norm) == 32
        spare = [ttnn.CoreCoord(x, y) for y in range(size.y) for x in range(size.x) if (x, y) not in used]
        assert len(spare) >= 16
        self.all = core_set(spare[:16] + pair.workers)
        self.workers = spare[:16]
        self.grid = core_set(self.workers)
        lo, hi = pair.stage.normalized_cols
        groups = [[], []]
        for worker, bank, reader, _ in pair.layout.assignments:
            index = pair.decode.logical_stripe(bank * pair.layout.readers + reader)
            groups[lo <= index * pair.decode.cols * 32 < hi].append((worker, index))
        self.peers = {}
        self.strips = []
        for owners, inputs in zip(groups, (raw, norm)):
            assert len(owners) % 3 == 0
            for begin in range(0, len(owners), 3):
                group = owners[begin : begin + 3]
                sources = self.workers[len(self.strips) : len(self.strips) + 2]
                for _, index in group:
                    self.peers[index] = coords(mesh, sources)
                for half, source in enumerate(sources):
                    self.strips.append((source, half, inputs, [c for c, _ in group]))
        assert len(self.peers) == 24 and len(self.strips) == 16

    def fragment(self, rows, sync):
        assert rows % 64 == 0 and rows <= 512
        rt, wt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, (c, half, inputs, workers) in enumerate(self.strips):
            rt[c.x][c.y] = [i, *coords(self.mesh, inputs), *sync(c, "up")]
            wt[c.x][c.y] = [half, *coords(self.mesh, workers)]

        def kernel(name, config, args):
            return ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name("strip_" + name + ".cpp")),
                core_ranges=self.grid,
                compile_time_args=[rows // 64],
                runtime_args=args,
                defines=[("NEMO_GDP_PANELS", "1")],
                config=config,
            )

        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        kernels = [
            kernel("read", ttnn.ReaderConfigDescriptor(), rt),
            kernel("compute", compute, ttnn.RuntimeArgs()),
            kernel("write", ttnn.WriterConfigDescriptor(), wt),
        ]
        # CB2 occupies the same address on both roles. Producers alternate
        # two 32-row slots while consumers use both for each 64-row panel.
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.all, initial_value=0) for i in (3, 4)]
        return kernels, [cb(self.all, [2], 192, BF16)], sems, []
