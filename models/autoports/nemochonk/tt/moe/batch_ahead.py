# SPDX-License-Identifier: Apache-2.0
"""Share the leader-only projection scratch with immutable stripes for the following layer."""

from pathlib import Path

import ttnn

from ..ahead_layout import batch_streams, column_streams, remaining_streams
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


def individual(mesh, size, reserved, targets, records, ahead, projection):
    """Serve destinations outside the 64 index workers on unused DSA cores."""
    streams = remaining_streams(size, reserved, targets, ahead.joined)
    cores = [ttnn.CoreCoord(*point) for point, *_ in streams]
    handoff = projection is not None
    if handoff:
        waits = projection.handoff(
            streams, coords(mesh, cores), [r[3] for r in records], ranges(cores), joined=ahead.joined
        )
    kernels, storage = [], []
    for port, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        args = ttnn.RuntimeArgs()
        subset = []
        for core, ((x, y), *ports) in zip(cores, streams, strict=True):
            if not ports[port]:
                continue
            subset.append(core)
            (index,) = ports[port]
            bank, slot, base, xy = records[index]
            if port == 0:
                # This spare worker also owns the expert destination.
                data = [bank, slot, base, ahead.buf.buffer_address(), xy, 0, ahead.delay]
            else:
                data = [ahead.delay, ahead.buf.buffer_address(), 1, bank, slot, base, xy]
            if handoff:
                data.append(waits[x, y][port])
            args[x][y] = data
        if not subset:
            continue
        region = ranges(subset)
        if port:
            fmt = ttnn.CBFormatDescriptor(buffer_index=55, data_format=BF16, page_size=2048)
            storage.append(
                ttnn.CBDescriptor(total_size=ahead.pages * 2048, core_ranges=region, format_descriptors=[fmt])
            )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name("batch_ahead.cpp" if port else "ahead.cpp")),
                core_ranges=region,
                compile_time_args=[ahead.pages, 55] if port else [ahead.pages],
                defines=[("NEMO_DSA_HANDOFF", "6")] if handoff else [],
                runtime_args=args,
                config=config,
            )
        )
    return kernels, storage


def relays(size, reserved, targets, records, buf, delay, pages, projection=None, waves=None):
    assert len(records) == len(targets) == 40
    assignments = batch_streams(size, reserved, targets)
    if waves is not None:
        first, columns, peers = waves
        assert projection is None and pages == 80
        if columns:
            assignments = column_streams(size, assignments, targets)
        assert tuple(pt for pt, *_ in assignments) == peers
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
        for index, ((x, y), *streams) in enumerate(assignments):
            seq = streams[port]
            assert 1 <= len(seq) <= 2
            slots = max(slots, len(seq))
            data = [delay, buf.buffer_address(), len(seq), *(v for j in seq for v in records[j])]
            if projection is not None:
                data.append(waits[x, y][port])
            if waves is not None:
                # Reader i signals relay i % len(peers). Both movers
                # observe the same cumulative local counters.
                data.extend((len(range(index, 64, len(peers))), first))
                # Column ordering changes which cores carry two streams.
                # The cached generic program requires a fixed count per core.
                # Preserve the n-dependent wait offsets, pad only the tail.
                data.extend([0] * (4 * (2 - len(seq))))
                assert len(data) == 13
            args[x][y] = data
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name("batch_ahead.cpp")),
                core_ranges=region,
                compile_time_args=[pages, 54 + port],
                defines=(
                    [("NEMO_DSA_WAVES", "1")]
                    if waves is not None
                    else [("NEMO_DSA_HANDOFF", "6")]
                    if projection is not None
                    else []
                ),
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
