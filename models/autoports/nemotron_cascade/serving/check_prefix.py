# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise exact prefix clipping and live-slot recycling without TT devices."""

import torch

from ..tt.prefix import PromptCache


class State:
    def __init__(self):
        self.saved = {}
        self.live = {}

    def prefill(self, tokens, pos, slot, table, *, restore, save, save_at):
        prefix = self.saved[restore] if restore else self.live[slot] if pos else []
        assert len(prefix) == pos
        sequence = prefix + tokens.tolist()
        if save:
            assert save >= 4 and pos < save_at <= len(sequence) and save_at % 128 == 0
            self.saved[save] = sequence[:save_at]
        self.live[slot] = sequence
        return sequence


def main():
    cache = PromptCache(2, 2)
    model = State()
    a = torch.arange(450)
    b = a + 7
    c = a + 19

    def submit(row, original, pos, end, slot):
        prior = len(model.live.get(slot, []))
        result = cache.prefill(model, row, original, pos, end, prior, slot, None)
        assert result == row[:end].tolist()

    submit(a, 300, 0, 128, 0)
    assert cache.clip(a, 300) == 0
    submit(a, 300, 128, 300, 0)
    assert cache.clip(a.tolist(), 299) == 256
    assert cache.clip(a, 255) == cache.clip(b, 299) == 0
    submit(b, 257, 0, 256, 1)
    submit(a, 450, 256, 450, 1)
    assert cache.clip(a, 448) == 384
    assert cache.clip(a, 300) == 256
    assert cache.clip(b, 300) == 0
    submit(c, 256, 0, 384, 0)
    assert cache.clip(c, 384) == 128
    assert cache.clip(a, 448) == 256
    assert cache.stats() == {"saves": 4, "hits": 1, "restored_tokens": 256}
    # Full pool with all 16 requests clipped before the next batch runs.
    # More than one batch of new saves must not disturb their hot entries.
    cache = PromptCache(16, 128)
    model = State()
    rows = [torch.arange(385) + i * 512 for i in range(160)]
    for i, row in enumerate(rows[:128]):
        submit(row, 385, 0, 385, i % 16)
    for row in rows[:16]:
        assert cache.clip(row, 384) == 384
    for i, row in enumerate(rows[128:]):
        submit(row, 385, 0, 385, i % 16)
    for row in rows[16:48]:
        assert cache.clip(row, 384) == 0
    for i, row in enumerate(rows[:16]):
        assert cache.clip(row, 383) == 0
        altered = row.clone()
        altered[383] += 1
        assert cache.clip(altered, 384) == 0
        submit(row, 385, 384, 385, i)
    assert cache.stats() == {"saves": 160, "hits": 16, "restored_tokens": 16 * 384}
    print("Aligned prefix restore, clipping, slot recycling, eviction and generated tail exclusion passed")


if __name__ == "__main__":
    main()
