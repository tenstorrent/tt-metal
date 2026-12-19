# SPDX-License-Identifier: Apache-2.0
"""Stage a protected GDP input stripe after each shared expert's last weight read."""


# 147 of the original 160 columns carry data. Give bank seven
# replicas of the last column of 12 unrotated, unprotected workers.
# Keep the last padding column unused so every bank skips at least one read.
SPARE_COLUMNS = (9, 14, 39, 54, 59, 64, 79, 84, 89, 114, 129, 134, 159)


def first_column(stripe):
    for head in range(6):
        owner, column = divmod((head * 784 + 704) // 32, 5)
        if owner == stripe:
            return column
    return 0


def interior_start(high, slot, last):
    return min(last, 10 if high else 16 + 4 * slot)


class NextInput:
    """One shard per shared worker. The next command reads it over the NoC.

    Gate and latent workers own other shards of this arena. Their relays
    during GDP must exclude *all* current input shards. Program completion
    separates shared writes from GDP reads, regardless of the start delay.
    """

    def __init__(self, buf, shared, layer, policy):
        self.delay, self.depth, self.mode = policy
        self.rebalance = self.mode in ("spare", "stagger", "ring")
        self.ring = self.mode == "ring"
        assert self.rebalance or self.mode in ("front", "spread", "tail", "band")
        self.buf, self.shared = buf, shared
        assert self.depth in (4, 6) and 0 <= self.delay <= 110000
        assert layer.shadow_v and not layer.rebalance and not layer.head_waves
        assert layer.cols == 5 and layer.readers == 4 and layer.stage.early_gate
        assert layer.stage.pace_output and not layer.stage.split_values
        assert len(shared.peers) == len(set(shared.peers)) == 32
        self.reserved = {(c.x, c.y) for c in shared.workers}
        assert len(self.reserved) == 32 and (0, 1) not in self.reserved
        self.tensors = [layer.projection_weights[0], layer.projection_weights[2]]
        self.sources = [layer.up_weight(*divmod(k, 4)) for k in range(32)]

        if self.rebalance or self.mode == "band":
            assert self.depth == 6 and self.delay == 100000
        if self.rebalance:
            # Replicas replace entire, unrotated BFP8_B columns. The BF16
            # stripe must still complete all 40 chunks before reusing CB19.
            assert layer.staged_chunks is not None
            self.chunks = layer.staged_chunks
            assert len(self.chunks) == 32 and self.chunks.count(32) == 13
            for i, count in enumerate(self.chunks):
                assert count == 40 or (count == 32 and not self.sources[i][2] and not first_column(i))
        else:
            self.chunks = (40,) * 32

    def skip(self, stripe):
        if self.mode == "spread":
            return 8 * (stripe % 4)
        if self.mode == "front":
            return 0
        _, slot, high = self.sources[stripe]
        last = self.chunks[stripe] - self.depth * (2 - high)
        if self.mode in ("tail", "spare"):
            return last
        # Keep DRAM issuing while each reader consumes its own L1 window.
        # Slot counts omit the BF16 stripe, independent of physical row order.
        return interior_start(high, slot, last)

    def written(self, stripe):
        pointer, slot, high = self.sources[stripe]
        step = 12 * (2048 if high else 1088)
        chunks = self.depth if high else 2 * self.depth
        assert chunks * step <= 80 * 2048
        return [
            self.buf.buffer_address(),
            pointer + slot * 40 * step,
            (first_column(stripe) * 8 + self.skip(stripe)) % 40,
            high,
            self.delay,
        ]

    def read(self, stripe, source, tile):
        assert self.sources[stripe] == source
        assert tile == first_column(stripe) * 96
        return [self.shared.peers[stripe], self.buf.buffer_address(), self.skip(stripe) * 12]
