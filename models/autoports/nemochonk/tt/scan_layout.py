# SPDX-License-Identifier: Apache-2.0
"""Worker placements for the five multicast streams and the striped tail."""


def strips(physical_columns):
    """Keep each multicast inside two columns, including its source.

    The two fabric senders stay at (9,9) and (10,9). The grid may have
    a physical column gap. Leave an even logical column spare to keep
    the number of split receiver rectangles minimal.
    """
    assert len(physical_columns) == 11 and list(physical_columns) == sorted(set(physical_columns))

    def pairs(spare):
        return tuple((i + (i >= spare), i + 1 + (i >= spare)) for i in range(0, 10, 2))

    def cost(spare):
        splits = sum(physical_columns[right] != physical_columns[left] + 1 for left, right in pairs(spare))
        return splits, abs(spare - 5), spare

    spare = min(range(0, 11, 2), key=cost)
    readers = []
    loaders = []
    for shard, (lo, hi) in enumerate(pairs(spare)):
        # NoC 0 goes toward increasing coordinates, NoC 1 toward
        # decreasing coordinates. No turn crosses a grid boundary.
        start = 0 if shard % 2 else 1
        loaders.append((hi, 8) if shard % 2 else (lo, 0))
        readers.append([(x, y) for x in (lo, hi) for y in range(start, start + 8)])

    # Retain seven dedicated tilizers near the center of the chip.
    loaders.extend((spare, y) for y in range(1, 8))
    occupied = set(loaders) | {(9, 9), (10, 9)} | {xy for group in readers for xy in group}
    readers.append([(x, y) for y in range(10) for x in range(11) if (x, y) not in occupied])
    assert len(readers[-1]) == 16
    return readers, loaders
