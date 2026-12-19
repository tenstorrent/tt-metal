# SPDX-License-Identifier: Apache-2.0
"""Complete the next layer's shortcut using workers outside the GDP grid."""

from copy import copy

import ttnn

from ..ahead_layout import prior_roles
from . import BF16, GATE, HERE, LATENT, READERS, Workers, compute, coords, ranges, ring


class Prior:
    precomputed = True
    roles = ()

    def __init__(self, b, old, moe):
        assert moe.precise and moe.correction and moe.dual and moe.gate_accumulators == 1
        assert moe.schedule == (129040391 | (1 << 31)) and not moe.profile_workers
        self.b, self.old, self.moe, self.mesh = b, old, moe, moe.mesh
        _, self.x, _, _, self.scores, self.decision, self.latent = b.scratch(
            3, 9 if moe.gate_fraction else 6, 3, 3, 1, 1, moe.latent_pages
        )
        self.tensors = [
            self.x,
            self.scores,
            self.decision,
            self.latent,
            moe.router.gamma,
            moe.router.bias,
            *moe.dense[GATE : LATENT + 1],
        ]
        assert len({a.buffer_address() for a in (self.x, self.scores, self.decision, self.latent, old)}) == 5

    def producer(self, layout, excluded):
        moe = self.moe
        grid = self.mesh.compute_with_storage_grid_size()
        reserved = {(c.x, c.y) for c, *_ in layout.assignments} | set(excluded) | {ring.BOUNDARY_CORE}
        targets = [[(c.x, c.y) for c in moe.workers[i].workers] for i in (GATE, LATENT)]
        leader, gates, latent = prior_roles((grid.x, grid.y), reserved, *targets)
        router = copy(moe.router)
        router.core = ttnn.CoreCoord(*leader)
        router.cores = ranges([router.core])
        router.xy = coords(self.mesh, [router.core])[0]
        groups = [
            Workers(self.mesh, role, [ttnn.CoreCoord(*xy) for xy in points])
            for role, points in ((GATE, gates), (LATENT, latent))
        ]
        peers = groups[1].peers + groups[0].peers
        cbs, kernels = router.fragment(
            self.b, self.old, self.x, self.scores, self.decision, peers, True, True, True, moe.gate_fraction
        )
        for kernel in kernels:
            kernel.defines = [
                *kernel.defines,
                ("NEMO_PRIOR_OUTPUT", "1"),
                ("NEMO_GATE_CORRECTION", "1"),
                ("NEMO_MOE_SCHEDULE", str(moe.schedule)),
                ("NEMO_BISECT", "1"),
            ]
            if moe.gate_fraction:
                kernel.defines = [*kernel.defines, ("NEMO_GATE_FRACTION", str(moe.gate_fraction))]
        active = router.cores
        for group, target, delay in zip(groups, (self.scores, self.latent), moe.prior, strict=True):
            role = group.role
            gate = role == GATE
            pair = gate or (moe.routed_precision & 1)
            wide = gate or (moe.routed_precision & 2)
            active = active.merge(group.cores)
            cb = group._cb
            cbs.extend(
                [
                    cb(0, BF16, 64, 192 if pair else 96, tiny=True),
                    cb(1, BF16, 2048, 96),
                    cb(16, ttnn.float32 if wide else BF16, 128 if wide else 64, 1, tiny=True),
                ]
            )
            rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            x = self.x.buffer_address() + (6144 if pair and moe.gate_fraction else 0)
            for i, c in enumerate(group.workers):
                rd[c.x][c.y] = [*divmod(i, READERS[role]), moe.dense[role].buffer_address(), delay]
                wr[c.x][c.y] = [*self.b.noc_xy, i, x, target.buffer_address(), router.xy]
            for name, config, rt, flags in (
                ("prior.cpp", ttnn.ReaderConfigDescriptor(), rd, [("NEMO_PRIOR_WEIGHTS", "1")]),
                ("prior.cpp", ttnn.WriterConfigDescriptor(), wr, []),
                ("worker.cpp", compute(), [], [("NEMO_PRIOR_OUTPUT", "1"), ("NEMO_GATE_CORRECTION", "1")]),
            ):
                if not gate and moe.routed_precision:
                    flags = [*flags, ("NEMO_ROUTED_PRECISION", str(moe.routed_precision))]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(HERE / name),
                        core_ranges=group.cores,
                        compile_time_args=[role],
                        runtime_args=rt,
                        config=config,
                        defines=flags,
                    )
                )
        return cbs, kernels, active
