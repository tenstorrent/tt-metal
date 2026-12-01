# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""perf experiment weighted_split: throughput-weighted contiguous unit split for blocks_rm_bank_coalesced.

The equal split gives every core the same unit count. On DRAM input the cores do not drain at the same
rate: every core reads from all DRAM banks, and the read data of one row of workers enters each run of
worker columns lying between two non-worker (DRAM / other) columns over that run's boundary links. A
run of n_seg worker columns shares those links n_seg ways, so its cores drain slower the longer the run.

Weight of a core = n_seg ** -ALPHA, with n_seg the number of worker columns in the core's run of
consecutive worker NoC x coordinates (a gap in the worker x coordinates is a non-worker column). The
units are split in the same column-first order, contiguous, in proportion to the weights (largest
remainder rounding). ALPHA = 0 is the equal split. Nothing here is a table of this chip: the runs come
from device.worker_core_from_logical_core of the grid the split already uses.

install(alpha) monkeypatches the regime's split_units (and its KERNEL_DIR to this dir's copy of the
HEAD kernels, so the baseline and the candidates share kernels the coordinator cannot change mid-run).
"""

from pathlib import Path

import ttnn

KDIR = Path(__file__).resolve().parent / "kernels"


def worker_runs(device, grid):
    """{logical x: worker columns in its run of consecutive worker NoC x coordinates}."""
    xs = [device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x for x in range(grid.x)]
    runs = {}
    start = 0
    for i in range(1, len(xs) + 1):
        if i == len(xs) or xs[i] != xs[i - 1] + 1:
            for j in range(start, i):
                runs[j] = i - start
            start = i
    return runs


def weighted_split_units(device, alpha, row_wise=False):
    """A split_units with the same signature/return, weighted by run length ** -alpha.
    Returns (num_cores, all_cores, max_count, min_count, assignment)."""

    def split(grid, num_units, row_wise=row_wise):
        num_cores, all_cores, g1, g2, _, _ = ttnn.split_work_to_cores(grid, num_units, row_wise=row_wise)
        cores = []
        for group in (g1, g2):
            cores += list(ttnn.corerange_to_cores(group, None, row_wise))
        if alpha == 0 or num_units <= len(cores):
            # Equal split (or one unit per core): keep split_work_to_cores's own fill.
            from ttnn.operations.g6_permute.g6_permute_program_descriptor import split_units

            return split_units(grid, num_units, row_wise)
        # Every core of the full grid: the weighted split always uses all of them.
        runs = worker_runs(device, grid)
        weights = [runs[c.x] ** -alpha for c in cores]
        total = sum(weights)
        exact = [num_units * w / total for w in weights]
        counts = [int(e) for e in exact]
        rest = num_units - sum(counts)
        for i in sorted(range(len(cores)), key=lambda i: exact[i] - counts[i], reverse=True)[:rest]:
            counts[i] += 1
        assert sum(counts) == num_units and min(counts) >= 1
        assignment = []
        start = 0
        for core, n in zip(cores, counts):
            assignment.append((core, start, n))
            start += n
        return num_cores, all_cores, max(counts), min(counts), assignment

    return split


def install(monkeypatch, regime_module, device, alpha):
    monkeypatch.setattr(regime_module, "KERNEL_DIR", KDIR)
    monkeypatch.setattr(regime_module, "split_units", weighted_split_units(device, alpha))
