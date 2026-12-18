# SPDX-License-Identifier: Apache-2.0
"""Core roles for the fused decode programs on one Blackhole chip."""
import ttnn


def m_cores(dev):
    """16 weight-streaming cores: owner index o = 2*bank + half. half 0 = the bank's optimal NOC0 worker, half 1 = a
    free neighbour in the same column (y+1, else y-1, else nearest free)."""
    g = dev.compute_with_storage_grid_size()
    opt = list(dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0))
    taken = {(c.x, c.y) for c in opt}
    partners = []
    for c in opt:
        for dy in (1, -1, 2, -2, 3, -3):
            y = c.y + dy
            if 0 <= y < g.y and (c.x, y) not in taken:
                taken.add((c.x, y))
                partners.append(ttnn.CoreCoord(c.x, y))
                break
        else:
            raise RuntimeError(f"no partner core for bank worker {c}")
    out = []
    for b in range(len(opt)):
        out += [ttnn.CoreCoord(opt[b].x, opt[b].y), partners[b]]
    return out


def a_cores(dev):
    g = dev.compute_with_storage_grid_size()
    m = {(c.x, c.y) for c in m_cores(dev)}
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x) if (x, y) not in m]


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
