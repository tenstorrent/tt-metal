# SPDX-License-Identifier: Apache-2.0
"""Vertical eight-worker lanes and slot ownership in grouped expert inference."""


def arrange(free, banks, layout):
    """Reserve one contiguous column per W1 lane, one worker per bank.

    Banks are indexed in the order used by the weight cache. The Y
    permutation only affects locality, not the order of rows in matmul.
    """
    assert len(banks) == 8
    choices = ((1, 2, 3), (7, 8, 9), (3, 5, 7))
    columns = choices[layout]
    lines = [(x, y) for x in columns for y in range(1, 9)]
    assert set(lines) <= free
    free.difference_update(lines)
    # Each bank has one destination in each column. Favor banks lower on
    # the grid for higher Y to limit the longest distance from DRAM.
    y = [0] * 8
    for slot, bank in enumerate(sorted(range(8), key=lambda b: banks[b].y), 1):
        y[bank] = slot

    def nearest(bank):
        candidate = min(free, key=lambda xy: (2 * abs(xy[1] - bank.y) + abs(xy[0] - bank.x), xy))
        free.remove(candidate)
        return candidate

    # Allocate W2 before the much lighter, fourth W1 (summation) lane.
    down = [nearest(bank) for bank in banks for _ in range(3)]
    up = []
    for bank, line in zip(banks, y):
        up.extend((x, line) for x in columns)
        up.append(nearest(bank))
    return up, down
