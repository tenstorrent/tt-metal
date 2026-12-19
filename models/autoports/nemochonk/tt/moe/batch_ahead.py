# SPDX-License-Identifier: Apache-2.0
"""Share the leader-only projection scratch with immutable stripes for the following layer."""

from pathlib import Path

import ttnn

from ..ahead_layout import batch_streams
from ..dense import BF16, coords
from . import GATE, LATENT, ranges
from .ahead import PAGES
from .multi import placement


class BatchAhead:
    def __init__(self, b, early_weights, layer, batch):
        assert early_weights is not None and early_weights is b.projection
        assert layer.dual and layer.striped and layer.reuse_window(batch)
        self.mesh = b.mesh_device
        self.buf = early_weights
        self.delay, self.pages = layer.batch_ahead
        assert 0 < self.pages <= PAGES and self.pages % 4 == 0
        self.weights = layer.dense[GATE : LATENT + 1]
        parallel = layer.parallel_shortcut and batch >= 8
        mode = layer.reader_mode if layer.reader_mode is not None else (5 if batch == 16 else 0)
        self.targets, _ = placement(b, 1 if parallel else min(batch, 4), mode)
        self.reserved = set(b.exclude)

    def producer(self, projection, recurrent):
        reserved = self.reserved | set(recurrent) | {(c.x, c.y) for c, *_ in projection.assignments}
        grid = self.mesh.compute_with_storage_grid_size()
        cores = []
        lanes = []
        for matrix, workers in zip(self.weights, self.targets[GATE : LATENT + 1], strict=True):
            for core, bank, slot in workers:
                assert (core.x, core.y) not in self.reserved
                cores.append(core)
                lanes.append([bank, slot, matrix.buffer_address()])
        records = [[*fields, xy] for fields, xy in zip(lanes, coords(self.mesh, cores), strict=True)]
        return relays(
            (grid.x, grid.y), reserved, [(c.x, c.y) for c in cores], records, self.buf, self.delay, self.pages
        )

    def consumer(self, group):
        assert [(c.x, c.y, b, r) for c, b, r in group.workers] == [
            (c.x, c.y, b, r) for c, b, r in self.targets[group.role]
        ]
        return ttnn.cb_descriptor_from_sharded_tensor(31, self.buf, 0, 2048 * self.pages, group.cores)


def relays(size, reserved, targets, records, buf, delay, pages, projection=None):
    assert len(records) == len(targets) == 40
    assignments = batch_streams(size, reserved, targets)
    readers = [ttnn.CoreCoord(x, y) for (x, y), *_ in assignments]
    region = ranges(readers)
    if projection is not None:
        peers = coords(projection.layer.mesh_device, readers)
        waits = projection.handoff(assignments, peers, [r[3] for r in records], region)
    kernels = []
    storage = []
    for port, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        args = ttnn.RuntimeArgs()
        slots = 0
        for (x, y), *streams in assignments:
            seq = streams[port]
            assert 1 <= len(seq) <= 2
            slots = max(slots, len(seq))
            data = [delay, buf.buffer_address(), len(seq), *(v for j in seq for v in records[j])]
            if projection is not None:
                data.append(waits[x, y][port])
            args[x][y] = data
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name("batch_ahead.cpp")),
                core_ranges=region,
                compile_time_args=[pages, 54 + port],
                defines=[("NEMO_DSA_HANDOFF", "6")] if projection is not None else [],
                runtime_args=args,
                config=config,
            )
        )
        storage.append(
            ttnn.CBDescriptor(
                total_size=slots * pages * 2048,
                core_ranges=region,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=54 + port, data_format=BF16, page_size=2048)],
            )
        )
    return kernels, storage
