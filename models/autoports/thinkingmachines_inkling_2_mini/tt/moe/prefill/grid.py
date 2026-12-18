# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Wide expert grid and translated NoC rectangles. Keep the original 72 output owners first."""

import ttnn

from ...rectangles import cover


def extended_grid(mesh):
    grid = mesh.compute_with_storage_grid_size()
    if grid.x < 9 or grid.y < 8 or grid.x * grid.y < 108:
        raise ValueError("Expected at least 108 workers including the 9x8 decoder grid")
    xy = [(i % 9, i // 9) for i in range(72)]
    extra = [(x, y) for y in range(grid.y) for x in range(grid.x) if x >= 9 or y >= 8]
    xy.extend(extra[:36])
    coords = [ttnn.CoreCoord(x, y) for x, y in xy]
    regions = [ttnn.CoreRange(ttnn.CoreCoord(l, t), ttnn.CoreCoord(r, b)) for l, t, r, b in cover(xy)]
    physical = [mesh.worker_core_from_logical_core(c) for c in coords]
    points = [(c.x, c.y) for c in physical]
    if len(set(points)) != 108 or any(min(p) < 0 or max(p) > 255 for p in points):
        raise ValueError("Invalid translated worker coordinates")
    rects = cover(points)
    covered = [(x, y) for l, t, r, b in rects for x in range(l, r + 1) for y in range(t, b + 1)]
    if sorted(covered) != sorted(points):
        raise ValueError("NoC rectangles must cover each worker once")
    args = [x | (y << 8) for x, y in points] + [len(rects), *(int.from_bytes(bytes(r), "little") for r in rects)]
    return coords, ttnn.CoreRangeSet(regions), args
