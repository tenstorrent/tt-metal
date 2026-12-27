# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/packing.py on random calls, prompts with shared prefixes among them: every token runs once and in order, no chunk is too long, nothing is
read before the chunk that writes it is done; short prompts do share chunks."""
import random

import pytest

from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.packing import Part, chunks


def call(rng):
    """rows of a call: some alone, some behind blocks that an earlier row of the call writes"""
    rows, free = [], iter(range(1, 10**6))
    for _ in range(rng.randint(1, 16)):
        whole = [r for r in rows if r[1] // 128 > r[0] // 128]
        if whole and rng.random() < 0.5:  # a prefix hit: whole blocks only, up to a block an earlier row writes
            _, e, b = rng.choice(whole)
            n = rng.randint(1, e // 128)
            start, blocks = 128 * n, list(b[:n])
        else:
            n = rng.choice([0, 0, 0, rng.randint(1, 40)])
            start, blocks = 128 * n, [next(free) for _ in range(n)]
        end = start + rng.choice([rng.randint(1, 128), rng.randint(1, 600), rng.randint(1, 3000)])
        blocks += [next(free) for _ in range(-(-end // 128) - n)]
        rows.append((start, end, blocks))
    return sorted(rows, key=lambda r: r[0])


@pytest.mark.parametrize("seed", range(4))
def test_nothing_is_read_before_it_is_written(seed):
    rng, shared = random.Random(seed), 0
    for _ in range(3000):
        rows = call(rng)
        writes = {b for s, e, bl in rows for b in bl[s // 128 :]}
        at, written = [s for s, _, _ in rows], set()
        for parts in chunks(rows, 512, 128):
            assert sum(-(-(p.end - p.start) // 128) for p in parts) <= 4 and len({p.row for p in parts}) == len(parts)
            for p in parts:
                assert p.start == at[p.row] and p.start % 128 == 0 and p.start < p.end
                assert all(b in written for b in rows[p.row][2][: p.start // 128] if b in writes), (rows, parts)
                at[p.row] = p.end
            for p in parts:
                written |= set(rows[p.row][2][p.start // 128 : -(-p.end // 128)])
            shared += len(parts) > 1
        assert at == [e for _, e, _ in rows]
    assert shared > 1000


def test_short_prompts_share():
    rows = [(0, 100, [i]) for i in range(16)]
    assert [len(c) for c in chunks(rows, 512, 128)] == [4, 4, 4, 4]
    assert chunks([(0, 700, list(range(6))), (0, 128, [9])], 512, 128) == [[Part(0, 0, 512)], [Part(0, 512, 700), Part(1, 0, 128)]]
    # the second prompt starts behind the first one's only block: not in the same chunk
    assert chunks([(0, 130, [1, 2]), (128, 200, [1, 3])], 512, 128) == [[Part(0, 0, 130)], [Part(1, 128, 200)]]
