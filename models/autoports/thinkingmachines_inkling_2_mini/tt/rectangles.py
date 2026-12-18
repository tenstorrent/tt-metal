# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Translated NoC coordinates can skip columns, even in a rectangular logical launch."""


def cover(points):
    remaining = set(points)
    result = []
    while remaining:
        left, top = min(remaining, key=lambda p: p[::-1])
        right, bottom = left, top
        while (right + 1, top) in remaining:
            right += 1
        while all((x, bottom + 1) in remaining for x in range(left, right + 1)):
            bottom += 1
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                remaining.remove((x, y))
        result.append((left, top, right, bottom))
    return result


def front_routes(coords):
    if len(coords) != 72 or len(set(coords)) != 72:
        raise ValueError("Expected 72 unique translated worker coordinates")
    args = [0] * 4
    for i, subset in enumerate((coords, coords[:52], coords[52:61], coords[61:])):
        rects = cover(subset)
        args[i] = len(args)
        args.append(len(rects))
        for bounds in rects:
            args.append(int.from_bytes(bytes(bounds), "little"))
    return [*coords[0], *args]
