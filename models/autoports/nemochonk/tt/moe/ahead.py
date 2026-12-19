# SPDX-License-Identifier: Apache-2.0
"""Stage immutable MoE columns on otherwise unused cores of the preceding GDP program."""

from pathlib import Path

import ttnn

from ..ahead_layout import assign, index_targets
from ..dense import BF16, ring
from . import GATE, LATENT, READERS, ranges

PAGES = 80


def workspace(mesh):
    # One shard per core. Leader excluded from both prefetch and consumption
    # so its shard remains available for projection scratch at B16.
    grid = mesh.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, (32, 32 * PAGES), ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.empty(
        [1, 1, 32, 32 * PAGES * grid.x * grid.y], dtype=BF16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=cfg
    )


class Ahead:
    def __init__(self, buf, moe, *, sparse=False):
        self.buf = buf
        self.mesh = moe.mesh
        self.delay, self.pages, last = moe.sparse_ahead if sparse else moe.ahead
        assert self.pages in (48, 64, 80) and last in (GATE, LATENT)
        self.relay = 0 if sparse else getattr(moe, "gdp_relay", 0)
        if self.relay:
            assert self.relay in (5, 10) and self.pages == 80 and last == LATENT
        self.direct = moe.sparse_direct if sparse else None
        self.waves = moe.sparse_waves if sparse else None
        self.wave_peers = ()
        if self.waves is not None:
            first, columns = self.waves
            assert self.direct is None and self.pages == 80 and last == LATENT
            assert first in (24, 32, 40, 48) and isinstance(columns, bool)
        self.joined = None
        if self.direct is not None:
            prefix, cap = self.direct
            assert self.pages == 80 and last == LATENT and prefix in (0, 48, 80) and cap in (4, 5)
        self.roles = range(GATE, last + 1)
        self.weights = [moe.dense[i] for i in self.roles]
        self.lanes = [
            ((c.x, c.y), xy, divmod(k, READERS[i]), moe.dense[i].buffer_address())
            for i in self.roles
            for k, (c, xy) in enumerate(zip(moe.workers[i].workers, moe.workers[i].peers, strict=True))
        ]
        assert all(c != ring.BOUNDARY_CORE for c, *_ in self.lanes)

    def producer(self, layout, excluded):
        grid = self.mesh.compute_with_storage_grid_size()
        reserved = {(c.x, c.y) for c, *_ in layout.assignments} | set(excluded) | {ring.BOUNDARY_CORE}
        lanes = assign((grid.x, grid.y), reserved, [c for c, *_ in self.lanes])
        args = ttnn.RuntimeArgs()
        cores = []
        for (x, y), (target, xy, (bank, slot), wt) in zip(lanes, self.lanes, strict=True):
            cores.append(ttnn.CoreCoord(x, y))
            args[x][y] = [bank, slot, wt, self.buf.buffer_address(), xy, int((x, y) != target), self.delay]
        return ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_name("ahead.cpp")),
            core_ranges=ranges(cores),
            compile_time_args=[self.pages],
            defines=[("NEMO_GDP_RELAY", str(self.relay))] if self.relay else [],
            runtime_args=args,
            config=ttnn.ReaderConfigDescriptor(),
        )

    def on_index(self, workers):
        targets = [c for c, *_ in self.lanes]
        self.joined = index_targets(workers, targets, self.direct[1])
        stripes = {}
        for i in self.joined:
            target, _, (bank, slot), wt = self.lanes[i]
            stripes[target] = [1, self.buf.buffer_address(), bank, slot, wt]
        return stripes

    def from_attention(self, spare, projection=None):
        from .batch_ahead import individual, relays

        grid = self.mesh.compute_with_storage_grid_size()
        size = (grid.x, grid.y)
        reserved = {(x, y) for x in range(grid.x) for y in range(grid.y)} - set(spare)
        targets = [c for c, *_ in self.lanes]
        records = [[bank, slot, wt, xy] for _, xy, (bank, slot), wt in self.lanes]
        if projection is not None:
            assert projection.buf is self.buf
        if self.direct is not None:
            assert self.joined is not None
            return individual(self.mesh, size, reserved, targets, records, self, projection)
        if self.waves is not None:
            assert projection is None and self.wave_peers
            return relays(
                size, reserved, targets, records, self.buf, self.delay, self.pages, waves=(*self.waves, self.wave_peers)
            )
        return relays(size, reserved, targets, records, self.buf, self.delay, self.pages, projection)

    def consumer(self, worker, cbs):
        # Pin the prefix in CB8. CB1 carries only the DRAM tail.
        assert worker.role in self.roles
        cbs[1] = worker._cb(1, BF16, 2048, 96 - self.pages)
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(8, self.buf, 0, 2048 * self.pages, worker.cores))
