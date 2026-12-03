# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace Blocker 1 (relpf/pone/audit_trace.md, state/pone_kern_to_trace.md): INDIRECT per-chunk values of P's
prepared programs. A value a kernel used to get as a per-run runtime arg (frozen by a trace) is read on the device from
the chunk scalar table (perf-trace's tt/chunk_scalars.ChunkScalars.table, uint32 [1, 64], rewritten before every chunk):
``Ind(word, shift, mul, add)`` stands for ((table[word] >> shift) * mul) + add. The op (e.g. tt/page_copy.PageCopy) then
prepares its program with the fork's indirect option (ttnn.bringup.prepare_program(..., indirect=, scalar_table=)) and the
kernel resolves the value at its start (kernels/pp_scalars.hpp). A plain int passed where an Ind may go keeps today's
direct path, bit for bit.

Switch: PONE_P_INDIRECT=1 (or PONE_P_TRACE=1) makes the converted call sites pass Ind values (eager or traced); default
off. The call sites' words are perf-trace's wiring; this module only carries them. No ttnn import at module load."""

from __future__ import annotations

import os
from dataclasses import dataclass

TABLE_WORDS = 64
U32 = 0xFFFFFFFF


def on() -> bool:
    """indirect values on (eager: PONE_P_INDIRECT=1; traced: PONE_P_TRACE=1 implies it)"""
    return os.environ.get("PONE_P_INDIRECT", "0") == "1" or os.environ.get("PONE_P_TRACE", "0") == "1"


@dataclass(frozen=True)
class Ind:
    """((table[word] >> shift) * mul) + add, uint32 arithmetic (wrapping), evaluated by the kernel at its start"""

    word: int
    shift: int = 0
    mul: int = 1
    add: int = 0

    def __post_init__(self):
        if not 0 <= int(self.word) < TABLE_WORDS:
            raise ValueError(f"Ind: word {self.word} outside the {TABLE_WORDS}-word table")
        if not 0 <= int(self.shift) < 32:
            raise ValueError(f"Ind: shift {self.shift} outside [0, 32)")
        for name in ("mul", "add"):
            if not 0 <= int(getattr(self, name)) <= U32:
                raise ValueError(f"Ind: {name} {getattr(self, name)} is not a uint32")

    @property
    def spec(self) -> int:
        """the run value of the slot (ttnn.bringup.prepared_program.indirect(word, shift))"""
        return int(self.word) | (int(self.shift) << 16)

    def value(self, words) -> int:
        """the value the kernel computes from the table words (host reference, CPU tests)"""
        return (((int(words[self.word]) >> int(self.shift)) * int(self.mul)) + int(self.add)) & U32


def const(v: int) -> Ind:
    """an Ind that reads a constant (word 0 times 0, plus v): a slot of an indirect program that does not vary"""
    return Ind(0, 0, 0, int(v) & U32)


def any_ind(values) -> bool:
    return any(isinstance(v, Ind) for v in values)


def split(values) -> tuple[list[int], list[tuple[int, int]]]:
    """run values of an all-indirect program: ints become const(v); -> (specs, affine (mul, add) per slot)"""
    inds = [v if isinstance(v, Ind) else const(v) for v in values]
    return [i.spec for i in inds], [(int(i.mul), int(i.add)) for i in inds]


_TABLE = {}  # id(mesh) -> (mesh, table tensor): perf-trace's ChunkScalars.table, registered at P's load


def set_table(mesh, table) -> None:
    """register the mesh's chunk scalar table (perf-trace: ChunkScalars(mesh).table, at load, before any capture)"""
    _TABLE[id(mesh)] = (mesh, table)


def table(mesh):
    """the registered table of ``mesh`` (an indirect call before set_table is a wiring error)"""
    hit = _TABLE.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        raise RuntimeError("indirect values: no chunk scalar table registered for this mesh (indirect.set_table)")
    return hit[1]
