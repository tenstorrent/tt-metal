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
