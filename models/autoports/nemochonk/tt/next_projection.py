# SPDX-License-Identifier: Apache-2.0
"""Read full BF16 DSA W1 chunks on extra workers of the preceding B1 GDP program."""

from pathlib import Path


class NextProjection:
    # Both the shared-expert lead into GDP and the lead into attention
    # use the 80-tile arena. One shard here belongs to exactly one GDP
    # reader, and contains two complete 32-tile DSA reads.
    pages = 64

    def __init__(self, buf, layer, policy):
        self.delay, self.mode = policy
        assert self.mode in ("tail", "middle", "raw") and 0 <= self.delay <= 75000
        assert layer.cols == layer.readers == 3 and not (layer.bfp8 or layer.rebalance)
        self.layer = layer
        self.buf = buf
        self.address = layer.weights.buffer_address()
        self.sources = {}

    def blocks(self, index):
        assert 0 <= index < 24
        # Two shortened W1 readers share bank 7 with one ordinary reader.
        if index in (21, 23):
            return 0, 0
        # The first twelve readers consume unnormalized inputs. Expose
        # the slower input banks to a third 64-tile segment in raw mode.
        count = 3 if self.mode == "raw" and index < 12 else 2
        first = 96 if self.mode == "middle" else 288 - count * self.pages
        return first, count

    def placement(self, size, reserved):
        free = {(x, y) for x in range(size[0]) for y in range(size[1])} - reserved
        targets = {3 * b + s: (core.x, core.y) for core, b, s, _ in self.layer.assignments}
        assert set(targets) == set(range(24)) and len(set(targets.values())) == 24
        needed = sum(self.blocks(i)[1] for i in targets)
        if len(free) < needed:
            raise ValueError(f"DSA W1 staging needs {needed} spare GDP workers but only {len(free)} are available")
        for j in range(3):
            for index, (tx, ty) in sorted(targets.items()):
                first, count = self.blocks(index)
                if j < count:
                    point = min(free, key=lambda p: (abs(p[0] - tx) + 2 * abs(p[1] - ty), p))
                    free.remove(point)
                    bank, slot = divmod(index, 3)
                    # The shared lead reader adds slot * 96 tiles to this
                    # base. W1 and W2 occupy 288 and 128 tiles per reader.
                    start = first + j * self.pages
                    base = self.address + (slot * (416 - 96) + start) * 2048
                    yield index, point, bank, slot, base

    def producer(self, layout, excluded):
        import ttnn

        from .dense import coords, ring
        from .moe import ranges

        mesh = self.layer.mesh_device
        grid = mesh.compute_with_storage_grid_size()
        reserved = {(c.x, c.y) for c, *_ in layout.assignments} | set(excluded) | {ring.BOUNDARY_CORE}
        records = list(self.placement((grid.x, grid.y), reserved))
        cores = [ttnn.CoreCoord(*point) for _, point, *_ in records]
        args = ttnn.RuntimeArgs()
        sources = {}
        for (index, (x, y), bank, slot, base), xy in zip(records, coords(mesh, cores), strict=True):
            # Each producer owns its own arena shard. No peer relay.
            args[x][y] = [bank, slot, base, self.buf.buffer_address(), xy, 0, self.delay]
            sources.setdefault(index, []).append(xy)
        assert not self.sources or self.sources == sources
        self.sources = sources
        return ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_name("moe") / "ahead.cpp"),
            core_ranges=ranges(cores),
            compile_time_args=[self.pages],
            runtime_args=args,
            config=ttnn.ReaderConfigDescriptor(),
        )

    def read(self, layer, index, columns):
        assert layer is self.layer and layer.weights.buffer_address() == self.address
        first, count = self.blocks(index)
        end = first + count * self.pages
        sources = self.sources.get(index, [])
        assert len(sources) == count and end <= columns * 96
        return [self.buf.buffer_address(), first, end, *sources, *([0] * (3 - count))]
