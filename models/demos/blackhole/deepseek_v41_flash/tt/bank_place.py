# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-chip DRAM-bank reader cores for the bank-streaming kernels (attn_front, SkinnyWoAB, SkinnyShared).

``ttnn.get_optimal_dram_bank_to_logical_worker_assignment(md, noc)`` answers for the first local chip only. The chips of a galaxy come in
two harvesting classes whose east-bank workers sit at different logical columns; on the class that does not match the first chip two
banks are read from a non-adjacent core at ~43 instead of 64 GB/s (344 vs 512 GB/s per chip), so those chips are the slowest of
every layer. DSV41_DENSE_PLACE=1 (read at call time) builds the program once per class with that class's own cores and
dispatches it per chip. Each bank's shard is still computed by one core in the same order, so the results are bit-identical.
"""

import os

import ttnn

NOC = ttnn.NOC.RISCV_0_default
_CHIPS = {}


def enabled():
    return os.environ.get("DSV41_DENSE_PLACE", "0") == "1"


def front_cores(md):
    """the stock assignment (first local chip), used on every chip when the switch is off."""
    return list(ttnn.get_optimal_dram_bank_to_logical_worker_assignment(md, NOC))


def classes(md):
    """[(cores tuple ordered by bank, [(row, col), ...])]: the chips grouped by their own assignment (cached per mesh)."""
    key = id(md)
    if key not in _CHIPS:
        rows, cols = tuple(md.shape)
        groups = {}
        for r in range(rows):
            for c in range(cols):
                a = md.get_optimal_dram_bank_to_logical_worker_assignment(NOC, ttnn.MeshCoordinate(r, c))
                cores = tuple((int(a[b].x), int(a[b].y)) for b in range(len(a)))
                groups.setdefault(cores, []).append((r, c))
        _CHIPS[key] = sorted(groups.items(), key=lambda kv: kv[1][0])
    return _CHIPS[key]


def _runs(chips):
    """row-wise runs of consecutive columns: one MeshCoordinateRange each."""
    out = []
    for r, c in sorted(chips):
        if out and out[-1][0] == r and out[-1][2] == c - 1:
            out[-1][2] = c
        else:
            out.append([r, c, c])
    return out


def generic_op(md, io, build):
    """build(cores: [CoreCoord] by bank) -> ProgramDescriptor; runs it with the stock cores on every chip (switch off, or one class),
    else one program per class."""
    if not enabled():
        return ttnn.generic_op(io, build(front_cores(md)))
    cls = classes(md)
    if len(cls) == 1:
        return ttnn.generic_op(io, build([ttnn.CoreCoord(x, y) for x, y in cls[0][0]]))
    mpd = ttnn.MeshProgramDescriptor()
    for cores, chips in cls:
        prog = build([ttnn.CoreCoord(x, y) for x, y in cores])
        for r, c0, c1 in _runs(chips):
            mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c0), ttnn.MeshCoordinate(r, c1))] = prog
    return ttnn.generic_op(io, mpd)
