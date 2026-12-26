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
    # A dormant conversation survives more requests than the snapshot
    # capacity when newer turns repeatedly extend the same other user.
    cache = PromptCache(2, 8)
    model = State()
    slow = torch.arange(257)
    fast = torch.arange(128 * 32 + 1) + 5000
    submit(slow, 257, 0, 257, 0)
    for n in range(1, 33):
        end = n * 128 + 1
        pos = cache.clip(fast, end - 1)
        assert pos == (n - 1) * 128
        submit(fast, end, pos, end, 1)
    assert cache.clip(slow, 256) == 256
    assert cache.clip(fast, 128) == 0
    assert cache.clip(fast, 128 * 32) == 128 * 32

    class Owner:
        # Same identity and lifetime semantics as vLLM's ConstantList.
        def __init__(self, ids):
            self.ids = ids

        def __getitem__(self, index):
            return self.ids[index]

    # More than a full cache replacement during a deferred prompt.
    # A duplicate request retains its own claim after one cancellation.
    pending = Owner(fast)
    other = Owner(fast)
    assert cache.claim(pending, 128 * 32) == 128 * 32
    assert cache.claim(other, 128 * 32) == 128 * 32
    assert len(cache.claims) == 2
    del other
    assert len(cache.claims) == 1
    for row in rows[:20]:
        submit(row, 385, 0, 385, 0)
    assert cache.clip(fast, 128 * 32) == 128 * 32
    submit(fast, len(fast), 128 * 32, len(fast), 0)
    del pending
    assert not cache.claims
    for row in rows[20:40]:
        submit(row, 385, 0, 385, 0)
    assert cache.clip(fast, 128 * 32) == 0

    # Retrying an unadmitted request must not leak pins. When all slots
    # have outstanding claims, skip publication and preserve every hit.
    cache = PromptCache(2, 2)
    model = State()
    submit(a, 300, 0, 300, 0)
    submit(b, 300, 0, 300, 1)
    pending = Owner(a)
    other = Owner(b)
    assert cache.claim(pending, 256) == cache.claim(pending, 256) == 256
    assert cache.claim(other, 256) == 256
    submit(c, 300, 0, 300, 1)
    assert cache.saves == 2 and cache.clip(c, 256) == 0
    submit(a, 300, 256, 300, 1)
    submit(b, 300, 256, 300, 0)
    assert cache.claim(pending, 0) == 0 and len(cache.claims) == 1
    submit(c, 300, 0, 300, 1)
    assert cache.clip(c, 256) == 256 and cache.clip(b, 256) == 256
    assert cache.clip(a, 256) == 0
    print("Retention, deferred clips, duplicate cancellation and saturated cache passed")
    print("Aligned prefix restore, clipping, slot recycling, eviction and generated tail exclusion passed")


if __name__ == "__main__":
    main()
