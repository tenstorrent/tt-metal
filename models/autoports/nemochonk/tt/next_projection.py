# SPDX-License-Identifier: Apache-2.0
"""Stage BF16 DSA projection chunks on extra workers of the preceding B1 GDP program."""

from pathlib import Path


class NextProjection:
    # One shard per GDP producer. W1-only modes store two 32-tile
    # chunks per shard. W2 modes use both shards of one DSA worker.
    pages = 64

    def __init__(self, buf, layer, policy):
        self.delay, self.mode = policy
        self.output = self.mode in ("output", "both", "later")
        if self.output:
            self.pages = 64 if self.mode == "output" else 80
        assert (self.output or self.mode in ("tail", "middle", "raw")) and 0 <= self.delay <= 75000
        assert layer.cols == layer.readers == 3 and not (layer.bfp8 or layer.rebalance)
        self.layer = layer
        self.buf = buf
        self.address = layer.weights.buffer_address()
        self.sources = {}
        self.relays = None
        self.releases = None

    def blocks(self, index):
        assert 0 <= index < 24
        if self.output:
            # Even the two short readers keep W2 at its physical offset.
            return 416 - 2 * self.pages, 2
        # Two shortened W1 readers share bank 7 with one ordinary reader.
        if index in (21, 23):
            return 0, 0
        # The first twelve readers consume unnormalized inputs. Expose
        # the slower input banks to a third 64-tile segment in raw mode.
        count = 3 if self.mode == "raw" and index < 12 else 2
        first = 96 if self.mode == "middle" else 288 - count * self.pages
        return first, count

    def output_placement(self, size, free, targets):
        # The projection writer pulls 128 W2 tiles per destination. Avoid
        # concentrating the replies on wraparound links. Charge both axis
        # orders and directions, since physical mappings can differ.
        assert all(0 <= x < size[0] and 0 <= y < size[1] for x, y in targets.values())

        def links(source, target):
            for dx in (1, -1):
                for first in (0, 1):
                    xy = list(source)
                    for axis in (first, 1 - first):
                        while xy[axis] != target[axis]:
                            yield (dx, first, axis, xy[0], xy[1])
                            xy[axis] = (xy[axis] + dx) % size[axis]

        remaining = set(free)
        traffic, reads, selected = {}, {}, {}
        # One reader from each bank per round. Use the first projection
        # reader as a proxy for the bank's nearest worker.
        order = sorted(targets, key=lambda i: (i % 3, i < 12, i))
        for j, pages in ((1, self.pages), (0, 128 - self.pages)):
            for i in order:
                bank = targets[i - i % 3]

                def cost(point):
                    # The DRAM burst during GDP has roughly twice the
                    # time of one W2 copy phase during the projection.
                    local = [2 * (traffic.get(e, 0) + pages) for e in links(point, targets[i])]
                    dram = [reads.get(e, 0) + self.pages for e in links(bank, point)]
                    return max((*local, *dram), default=0), sum(local) + sum(dram), point

                p = min(remaining, key=cost)
                remaining.remove(p)
                selected[i, j] = p
                for edge in links(p, targets[i]):
                    traffic[edge] = traffic.get(edge, 0) + pages
                for edge in links(bank, p):
                    reads[edge] = reads.get(edge, 0) + self.pages
        return selected

    def placement(self, size, reserved):
        free = {(x, y) for x in range(size[0]) for y in range(size[1])} - reserved
        targets = {3 * b + s: (core.x, core.y) for core, b, s, _ in self.layer.assignments}
        assert set(targets) == set(range(24)) and len(set(targets.values())) == 24
        needed = sum(self.blocks(i)[1] for i in targets)
        if len(free) < needed:
            raise ValueError(f"DSA staging needs {needed} spare GDP workers but only {len(free)} are available")
        selected = self.output_placement(size, free, targets) if self.output else None
        for j in range(3):
            for index, (tx, ty) in sorted(targets.items()):
                first, count = self.blocks(index)
                if j < count:
                    point = (
                        selected[index, j]
                        if selected is not None
                        else min(free, key=lambda p: (abs(p[0] - tx) + 2 * abs(p[1] - ty), p))
                    )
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

    def handoff(self, streams, peers, targets, region, *, joined=()):
        """Map reused L1 shards to their final reader and the relay about to write them."""
        owners = {xy: i for i, shards in self.sources.items() for xy in shards}
        assert owners and len(owners) == sum(map(len, self.sources.values()))
        assert len(peers) == len(set(peers)) == len(streams)
        assert len(targets) == len(set(targets)) == 40
        # Active scan workers have the global projection join already.
        # The remaining destinations still need a per-reader handoff.
        sent = [i for _, left, right in streams for i in left + right]
        assert sorted([*joined, *sent]) == list(range(40))
        releases = [[] for _ in range(24)]
        waits = {}
        for (core, left, right), peer in zip(streams, peers, strict=True):
            users = [{owners[targets[i]] for i in seq if targets[i] in owners} for seq in (left, right)]
            # Each relay core has one counter for both movers. Send once
            # per distinct reader, even when both ports overwrite its data.
            readers = users[0] | users[1]
            for index in readers:
                releases[index].append(peer)
            waits[core] = tuple(len(readers) if port else 0 for port in users)
        assert all(len(destinations) <= 3 for destinations in releases)
        assert self.releases is None or self.releases == releases
        self.releases, self.relays = releases, region
        return waits

    def read(self, layer, index, columns):
        assert layer is self.layer and layer.weights.buffer_address() == self.address
        first, count = self.blocks(index)
        end = first + count * self.pages
        sources = self.sources.get(index, [])
        if self.output:
            assert end == 416 and len(sources) == count == 2
            # The first 32 tiles of shard zero are W1 only for full
            # stripes at depth 80. Short W1 readers skip the padding.
            if self.pages == 80 and columns == 3:
                return [self.buf.buffer_address(), 256, 288, sources[0], 0, 0]
            return [self.buf.buffer_address(), 0, 0, 0, 0, 0]
        assert len(sources) == count and end <= columns * 96
        data = [self.buf.buffer_address(), first, end, *sources, *([0] * (3 - count))]
        if self.releases is not None:
            peers = self.releases[index]
            data.extend([len(peers), *peers, *([0] * (3 - len(peers)))])
        return data

    def write(self, index):
        """Give the writer both W2 sources and the peers awaiting their release."""
        assert self.output and len(self.sources[index]) == 2
        data = [self.buf.buffer_address(), *self.sources[index]]
        if self.releases is not None:
            peers = self.releases[index]
            assert len(peers) <= 2
            data.extend([len(peers), *peers, *([0] * (2 - len(peers)))])
        return data
