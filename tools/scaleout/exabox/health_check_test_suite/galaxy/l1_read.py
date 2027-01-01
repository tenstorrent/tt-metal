#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""l1_read.py: every worker core of every chip reads its whole L1 over and over and looks at its ECC counters.

A weak L1 cell fails once in many reads, and a load reads only the part of L1 it uses. Here each core reads all of it
about 44,000 times a second and looks after every pass (l1_read.cpp). It writes the place again after each error: a flipped
bit that only stayed there is seen once (WARN), a weak cell or bank again (FAIL)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mesh_check

LAUNCH, PASSES, HITS, WEAK, FILLED, SINGLE, DOUBLE, ROW, BANKS, NODE = range(10)  # as in l1_read.cpp
PATTERNS = [0x55555555, 0xAAAAAAAA, 0, 0xFFFFFFFF]
KB = 1024
END = 3071 * 512  # a read of L1's last row reaches the unpopulated rows and counts errors on every core


class Read:
    """the buffers on the mesh: nearly all free L1, and the result words"""

    def __init__(self, ttnn, mesh):
        self.ttnn, self.mesh = ttnn, mesh
        self.cores, self.span = mesh_check.worker_cores(ttnn, mesh)
        free = ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
        self.size = (free - KB) // KB * KB
        self.io = [
            mesh_check.l1_tensor(ttnn, mesh, self.span, *shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            for shape in ((1, mesh_check.WORDS), (self.size // KB, KB // 4))
        ]

    def launch(self, n, ms):
        """ms milliseconds of reads with pattern n; {(chip, core): words}"""
        ttnn, args = self.ttnn, self.ttnn.RuntimeArgs()
        for x, y in self.cores:
            args[x][y] = [n, PATTERNS[n % len(PATTERNS)], ms]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).resolve().with_name("l1_read.cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.span,
            compile_time_args=[self.io[1].buffer_address(), self.size, self.io[0].buffer_address(), END],
            runtime_args=args,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        ttnn.generic_op(self.io, ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[]))
        chips = mesh_check.words(ttnn, self.mesh, self.io[0])
        return {(c, xy): w for c, chip in enumerate(chips) for xy, w in zip(self.cores, chip)}


def add(total, res):
    """one launch's words onto {(chip, core): [passes, passes with an error, those that prove a weak cell, those with it in
    the buffer, single, double, {(banks, row)}, noc0 x-y]}"""
    for k, r in res.items():
        t = total.setdefault(k, [0, 0, 0, 0, 0, 0, set(), ""])
        for i, w in enumerate((PASSES, HITS, WEAK, FILLED, SINGLE, DOUBLE)):
            t[i] += r[w]
        t[7] = f"{r[NODE] & 63}-{r[NODE] >> 6 & 63}"
        if r[HITS] and r[ROW] != 0xFFFF:
            t[2] += any(row == r[ROW] for _, row in t[6])  # the row of an earlier launch: written since
            t[6].add((",".join(str(b) for b in range(32) if r[BANKS] >> b & 1) or "?", r[ROW]))


def judge(total):
    """{(chip, core): 'FAIL' | 'WARN'}: weak L1 is an error at the same row again after it was written, an
    uncorrectable one in the buffer, or a second one there, at any row; one error may be a flipped bit that stayed, and
    more outside the buffer L1 not written since a reset"""
    return {k: "FAIL" if t[2] or t[3] > 1 else "WARN" for k, t in total.items() if t[1]}


def check(ttnn, mesh, bdfs, wall_s, beat):
    """Reads for wall_s seconds, up to twice more while a core has only a WARN. Prints an 'L1 ECC FAIL' or 'L1 ECC WARN'
    line per core with an error and one summary line; returns the failed chips' PCI addresses."""
    total, err = {}, None
    try:
        s = Read(ttnn, mesh)
        first = len(PATTERNS) * math.ceil(wall_s / 12 or 1)  # launches of 3 s at most: the core's 32-bit clock
        for n in range(first + 2 * len(PATTERNS)):
            if n >= first and n % len(PATTERNS) == 0 and "WARN" not in judge(total).values():
                break
            beat(f"l1 read {n}")
            res = s.launch(n, int(wall_s * 1000 / first))
            if any(r[LAUNCH] != n + 1 for r in res.values()):
                raise RuntimeError("not every core ran the reads")
            add(total, res)
    except Exception as e:  # noqa: BLE001
        err = e  # what the launches before it found counts
    found = judge(total)
    for (chip, (x, y)), v in sorted(found.items()):
        passes, hits, weak, filled, single, double, at, noc0 = total[(chip, (x, y))]
        where = "".join(f"; bank {b} row {r}" for b, r in sorted(at)[:4])
        print(
            f"L1 ECC {v} {mesh_check.name(bdfs[chip])}: core {x},{y} (noc0 {noc0}): single-bit {single}, "
            f"double-bit {double} in {hits} of {passes} reads of its whole L1, "
            f"{weak} of them again at a row just written, {filled} in the buffer the check had written{where}"
        )
    bad = {bdfs[chip] for (chip, _), v in found.items() if v == "FAIL"}
    print(
        f"L1 read: {len(bdfs)} chips, {len(total) // len(bdfs)} cores each, at least {min((t[0] for t in total.values()), default=0)} reads of the whole L1 a "
        f"core, {len(bad)} chips with a weak L1 core, {sum(v == 'WARN' for v in found.values())} cores with an error that "
        "did not come again",
        flush=True,
    )
    if err:
        err.failed = bad
        raise err
    return bad


if __name__ == "__main__":
    sys.exit(mesh_check.main("L1 ECC", check, __doc__))
