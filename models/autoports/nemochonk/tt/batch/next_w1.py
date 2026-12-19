# SPDX-License-Identifier: Apache-2.0
"""B16 expert drain trial. Two existing projection shards per next GDP W1 reader."""

from ..next_input import first_column


class NextW1:
    # The normalized router scatter occupies bytes [0,12288) on each gate
    # and [0,4096) on each latent shard. These bytes remain live independently
    # on *both* sides of the expert command. The projection leader is excluded.
    OFFSET = 12288

    def __init__(self, b, buf, layer):
        assert b.capacity == 16 and b.mixed_w1 == "row12_tall"
        assert buf is not None and b.projection is buf
        assert b.batch_next_w1 in (4, 6)
        assert layer.shadow_v and layer.protect_v and not layer.rebalance and not layer.head_waves
        assert layer.cols == 5 and layer.readers == 4
        self.buf, self.layer, self.depth = buf, layer, b.batch_next_w1
        self.addr = buf.buffer_address() + self.OFFSET
        self.tensors = [layer.projection_weights[0], layer.projection_weights[2]]
        self.sources = [layer.up_weight(*divmod(k, 4)) for k in range(32)]
        self.leader = b.rows[0]

    def connect(self, shared, gate, down, up):
        """The weight NCRISCs read into their own shards. No relay CBs."""
        self.targets, self.down = {}, {}
        self.publishers = [[], []]
        seen = {self.leader}
        for group, width, start, half in ((shared, 4, 0, 0), (gate, 2, 0, 1), (up, 2, 2, 1), (down, 3, 0, None)):
            for k, ((_, bank, slot), xy) in enumerate(zip(group.workers, group.peers, strict=True)):
                assert xy not in seen and (bank, slot - start) == divmod(k, width)
                seen.add(xy)
                if half is None:
                    self.down[xy] = bank
                else:
                    self.targets[xy] = (4 * bank + slot, half)
        assert len(self.targets) == 64 and len(self.down) == 24
        for b in range(8):
            self.publishers[0].extend(shared.peers[b * 4 : b * 4 + 4])
            self.publishers[1].extend(gate.peers[b * 2 : b * 2 + 2] + up.peers[b * 2 : b * 2 + 2])
        assert all(self.targets[xy] == (k, j) for j, peers in enumerate(self.publishers) for k, xy in enumerate(peers))

    def start(self, high):
        # Leave at least the initial credits in DRAM. Low and high chunks
        # switch to peers at different points to keep the bank busy.
        return 11 if high else (22 if self.depth == 6 else 24)

    def produce(self, xy, bank):
        if xy in self.down:
            assert self.down[xy] == bank
            # Three down readers on each bank retire all tagged reads
            # before waking that bank's eight independent publishers.
            return [c for peers in self.publishers for c in peers[4 * bank : 4 * bank + 4]]
        stripe, half = self.targets[xy]
        assert stripe // 4 == bank
        base, slot, high = self.sources[stripe]
        step = 12 * (2048 if high else 1088)
        count = self.depth if high else 3 * self.depth // 2
        assert self.OFFSET + step * count <= 80 * 2048 and self.start(high) + 2 * count <= 40
        first = (first_column(stripe) * 8 + self.start(high) + half * count) % 40
        return [self.addr, base + slot * 40 * step, first, high]

    def read(self, stripe, source, tile):
        assert self.sources[stripe] == source and tile == first_column(stripe) * 96
        left, right = self.publishers
        return [left[stripe], self.addr, self.start(source[2]) * 12, right[stripe]]
