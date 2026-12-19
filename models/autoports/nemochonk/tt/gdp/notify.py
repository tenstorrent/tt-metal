# SPDX-License-Identifier: Apache-2.0
"""Completion points for the B1 five-tile W1 stripes."""


def notifications(stripe, rotation, heads, split):
    """Return early receiver, completion count and remaining receivers.

    Each head reads all 784 entries, including padding. Rotation starts at
    the gate tile and wraps around within the worker's 160 entries. A tile
    spanning two heads contributes to both completion counts.
    """
    assert len(heads) == 6 and all(heads) and 0 <= stripe < 32 and 0 <= rotation < 5
    completed = {}
    for i in range(5):
        start = 160 * stripe + 32 * ((rotation + i) % 5)
        for h in range(start // 784, min(6, (start + 31) // 784 + 1)):
            completed[h] = i + 1
    early = count = 0
    if split and len(completed) == 2:
        h = min(completed, key=completed.get)
        count = completed.pop(h)
        assert 1 < count < 5
        early = heads[h]
    trailing = [heads[h] for h in completed]
    return [early, count] + trailing + [0] * (2 - len(trailing))


def query_key_signals(heads, replicas, rotations):
    """Notify once per (reader, head), after its final Q or K stripe is visible."""
    assert len(heads) == len(set(heads)) == 6 and all(heads)
    assert len(replicas) == 13 and replicas[-1] == 159
    assert len(rotations) == 32
    counts = [0] * len(heads)
    signals = []
    columns = []
    for stripe, rotate in enumerate(rotations):
        end = stripe * 5 + 4
        count = 4 if end in replicas else 5
        assert 0 <= rotate < 5 and (count == 5 or rotate == 0)
        last = {}
        for i in range(count):
            col = stripe * 5 + (rotate + i) % 5
            if col >= 147:
                col = replicas[col - 147]
            columns.append(col)
            # Odd heads start at a half-tile offset. A column can straddle
            # a boundary but never contain Q or K from two different heads.
            for channel in (32 * col, 32 * col + 16):
                head, offset = divmod(channel, 784)
                if offset < 512:
                    last[head] = i
        row = [0] * 5
        for h, i in last.items():
            assert not row[i]
            row[i] = heads[h]
            counts[h] += 1
        signals.append(row)
    assert sorted(columns) == list(range(147))
    assert all(0 < n < 16 for n in counts)
    return signals, sum(n << (4 * h) for h, n in enumerate(counts))
