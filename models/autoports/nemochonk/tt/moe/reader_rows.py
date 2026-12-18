# SPDX-License-Identifier: Apache-2.0
"""Reserve NoC0 readers for the two busiest projections before placing shared work."""


def reserve(free, banks, stripes, mode):
    """Assign one stripe per bank per round. Break ties identically on each mesh rank.

    Low bits prefer workers east of the bank, on the bank row, or both.
    The high bit alternates which projection is closer to DRAM by bank.
    Mutate the caller's free set to leave all reserved workers excluded.
    """
    assert 1 <= mode <= 7
    east = bool(mode & 1)
    row = bool(mode & 2)
    count = len(banks)
    result = [[] for _ in banks]
    for lane in range(stripes):
        for index in sorted(range(count), key=lambda b: (-banks[b].x, b)):
            bank = banks[index]

            def cost(point):
                x, y = point
                dx, dy = x - bank.x, y - bank.y
                return (
                    (24 if east and dx < 0 else 0) + (16 if row and dy else 0) + 2 * abs(dy) + abs(dx),
                    dy > 0,
                    x,
                    y,
                )

            chosen = min(free, key=cost)
            free.remove(chosen)
            result[index].append(chosen)
    if mode & 4:
        for group in result[1::2]:
            for j in range(0, stripes - 1, 2):
                group[j], group[j + 1] = group[j + 1], group[j]
    return result
