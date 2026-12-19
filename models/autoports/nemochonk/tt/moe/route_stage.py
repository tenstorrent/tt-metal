# SPDX-License-Identifier: Apache-2.0
"""Prepare the next MoE's shortcut on unused batched GDP workers."""

from pathlib import Path

import ttnn

from ..dense import coords, ring
from ..gdp.prefill_op import compute_config
from . import GATE, LATENT, ranges
from .multi import placement

HERE = Path(__file__).parent


class RouteStage:
    _cb = ring.DecodeBoundary._cb

    def __init__(self, b, buf, layer, old):
        assert buf is not None and buf is b.projection
        assert layer.parallel_shortcut and layer.precise and layer.correction and layer.gate_fraction
        assert layer.dual and layer.striped and layer.route_input == 2 and layer.reuse_window(16)
        assert old.dtype == ttnn.float32 and b.capacity == 16
        self.b, self.buf, self.layer, self.old = b, buf, layer, old
        self.mode = layer.route_stage
        assert self.mode in (1, 2)
        mode = layer.reader_mode if layer.reader_mode is not None else 5
        targets, _ = placement(b, 1, mode)
        self.peers = {role: coords(b.mesh_device, [c for c, _, _ in targets[role]]) for role in (GATE, LATENT)}
        assert len(self.peers[GATE]) == 16 and len(self.peers[LATENT]) == 24
        self.out = b.scratch("shortcut", 9) if self.mode == 1 else buf
        self.weights = [layer.router.gamma] + ([self.out] if self.mode == 1 else [])

    def producer(self, projection, recurrent):
        b, layer = self.b, self.layer
        reserved = set(b.exclude) | set(recurrent) | {(c.x, c.y) for c, *_ in projection.assignments}
        grid = b.mesh_device.compute_with_storage_grid_size()
        free = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in reserved]
        assert len(free) >= 8
        # Select across the free rows. Each worker processes users u and u+8.
        helpers = [free[i * len(free) // 8] for i in range(8)]
        self.cores = ranges([ttnn.CoreCoord(x, y) for x, y in helpers])
        cb = self._cb
        cbs = [
            cb(3, 2 * 36864, ttnn.float32),
            cb(5, 6144),
            cb(6, 2048),
            cb(7, 12288, ttnn.float32),
            cb(8, 4096, ttnn.float32),
            cb(9, 4096, ttnn.float32),
            cb(10, 2 * 18432),
            cb(11, 12288, ttnn.float32),
        ]
        rd, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for u, (x, y) in enumerate(helpers):
            rd[x][y] = [
                u,
                self.old.buffer_address(),
                layer.router.gamma.buffer_address(),
                self.out.buffer_address(),
                b.rows[u],
                b.rows[u + 8],
                *self.peers[GATE],
                *self.peers[LATENT],
            ]
            cm[x][y] = layer.router.scalars
        reader = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "route_stage.cpp"),
            core_ranges=self.cores,
            compile_time_args=ttnn.TensorAccessorArgs(layer.router.gamma).get_compile_time_args(),
            defines=[("NEMO_ROUTE_STAGE", str(self.mode))]
            + ([("NEMO_ROUTED_PRECISION", str(layer.routed_precision))] if layer.routed_precision & 1 else []),
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        )
        mix = ttnn.KernelDescriptor(
            kernel_source=str(HERE.parent / "terminal/readout.cpp"),
            core_ranges=self.cores,
            compile_time_args=[2],
            defines=[
                ("NEMO_FP32_IN", "1"),
                ("EXACT_MIX", "1"),
                ("NEMO_GATE_CORRECTION", "1"),
                ("NEMO_GATE_FRACTION", str(layer.gate_fraction)),
            ],
            runtime_args=cm,
            config=compute_config([3, 7, 8, 11]),
        )
        return [reader, mix], cbs
