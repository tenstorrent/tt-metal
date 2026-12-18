# SPDX-License-Identifier: Apache-2.0
"""Two independent 64-row W1 panels share one BF16 stripe from DRAM."""

from pathlib import Path

import ttnn

from ...dense import BF16, coords
from ...gdp.prefill_op import cb, core_set


class PairedUp:
    def __init__(self, pair, norm):
        self.mesh = mesh = pair.mesh
        self.pair = pair
        self.norm = norm
        assert len(norm) == len(pair.workers) == 24 and pair.decode.cols == 3 and not pair.decode.bfp8
        used = {(c.x, c.y) for c in norm + pair.workers}
        assert len(used) == 48
        size = mesh.compute_with_storage_grid_size()
        spare = [ttnn.CoreCoord(x, y) for y in range(size.y) for x in range(size.x) if (x, y) not in used]
        assert len(spare) >= 56
        self.others = []
        for c in pair.workers:
            peer = min(spare, key=lambda p: abs(p.x - c.x) + abs(p.y - c.y))
            self.others.append(peer)
            spare.remove(peer)
        self.workers = pair.workers + self.others
        self.grid = core_set(self.workers)

    def fragment(self, rows, raw, projected, sync):
        assert len(raw) == 32 and rows % 128 == 0 and 128 <= rows <= 512
        rt, wt, ct = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        d = self.pair.decode
        stage = self.pair.stage
        source = coords(self.mesh, raw)
        norm = coords(self.mesh, self.norm)
        lo, hi = stage.normalized_cols
        for (leader, bank, reader, vc), mirror in zip(self.pair.layout.assignments, self.others):
            stripe = d.logical_stripe(bank * 3 + reader)
            inputs = norm if lo <= stripe * 96 < hi else source
            for rank, (core, other) in enumerate(((leader, mirror), (mirror, leader))):
                rt[core.x][core.y] = [
                    d.weights.buffer_address(),
                    bank,
                    reader * (3 * 96 + 4 * 32) * 2048,
                    rows,
                    vc,
                    rank,
                    *coords(self.mesh, [other]),
                ]
                wt[core.x][core.y] = [
                    stripe,
                    rows,
                    0,
                    projected.buffer_address(),
                    rank,
                    len(inputs),
                    1,
                    *inputs,
                    *([0] * (32 - len(inputs))),
                    *sync(core, "up"),
                ]
                ct[core.x][core.y] = [rows // 2]
        options = [("NEMO_GDP_PANELS", "1"), ("NEMO_L1_X", "1"), ("DSA_PAIRED_UP", "1")]
        if stage.prefetch_panels:
            options.append(("DSA_PREFETCH", "1"))
        here = Path(__file__).parent
        projection = here.parent.parent / "gdp" / "projection"

        def kernel(path, cfg, runtime, extra=()):
            return ttnn.KernelDescriptor(
                kernel_source=str(path),
                core_ranges=self.grid,
                compile_time_args=[2, 32, 3, 4, 0, 1, 12, 1, 2304, *extra],
                runtime_args=runtime,
                config=cfg,
                defines=options,
            )

        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        kernels = [
            kernel(here / "paired_read.cpp", ttnn.ReaderConfigDescriptor(), rt),
            kernel(
                projection / "dsa_io.cpp",
                ttnn.WriterConfigDescriptor(),
                wt,
                ttnn.TensorAccessorArgs(projected).get_compile_time_args(),
            ),
            kernel(projection / "dsa_compute.cpp", compute, ct),
        ]
        cbs = [cb(self.grid, [i], size, BF16) for i, size in [(1, 48), (2, 192), (16, 6)]]
        sems = [ttnn.SemaphoreDescriptor(id=3, core_ranges=self.grid, initial_value=0)]
        return kernels, cbs, sems, [d.weights]
