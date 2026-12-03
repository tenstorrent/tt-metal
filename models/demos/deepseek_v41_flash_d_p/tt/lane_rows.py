# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PACKED_GLUED_DYNAMIC=on (PB.7C): a glued chunk's rope rows of every piece, each chip its own rows, in ONE program.

NC.7 (OWNER 2026-11-27, native C++ port series): GluedRows runs as the native C++ op ttnn.chunk_program (kind glued
rows: the kernel's common-value form, moved to ttnn/cpp/ttnn/operations/chunk_program/device/kernels/glued_rows.cpp)
and takes several tables of one geometry in ONE program (``glued_rows_many``: the RoPE cos and sin of one start, the
same pieces). P1.8 (OWNER 2026-12-01): the Python prepared route is gone with ttnn.bringup.prepare_program /
run_prepared. CU.1 (OWNER 2026-12-02) removed GluedRows' Python descriptor (``_GKERNEL``, ``GluedRows._build``) and the
fixed-lane LaneRows (PB.3K: ``_KERNEL``, ``_pieces``, ``LaneRows``, ``lane_rows``; no tt/ code made a LaneStarts after
PB.9G); bringup/REMOVED.md."""

from __future__ import annotations

import ttnn

from .common import DRAM, SP_AXIS, TP_AXIS
from .packed import GLUED_MAX

NCORES = 4  # cores a chip (data movement; a [NCORES, 1] row from (0, 0))
BATCH_BYTES = 16384  # L1 bytes of the pages read a NoC barrier

# ---------------------------------------------------------------------------------------------- PB.7C: glued pieces
# GluedRows: pieces an SP row (a glued chunk's segments, <= GLUED_MAX, and its tail pad): 8 at 6 segments, PK8.1 10
GMAXP = GLUED_MAX + 2
GWORDS = 1 + 2 * GMAXP  # GluedRows: values an SP row [pieces, (source unit, units | destination unit << 16) x GMAXP]


def glued_pieces(starts, n: int, sp: int, unit: int) -> list:
    """Per SP row r: [(source unit, units, destination unit)] of the glued natural rows [r R, (r + 1) R), R = n / sp,
    ``starts`` ((first table row, rows), ...) in row order (tt/rope.GluedStarts), units of ``unit`` rows."""
    R = n // sp
    out = [[] for _ in range(sp)]
    off = 0
    for s, k in starts:
        s, k = int(s), int(k)
        if k <= 0:
            continue
        for r in range(off // R, min(sp, (off + k - 1) // R + 1)):
            a, b = max(off, r * R), min(off + k, (r + 1) * R)
            if a < b:
                assert (s + a - off) % unit == 0 and (b - a) % unit == 0 and (a - r * R) % unit == 0, (s, a, b, unit)
                out[r].append(((s + a - off) // unit, (b - a) // unit, (a - r * R) // unit))
        off += k
    assert off == n, (off, n)
    for ps in out:
        assert 1 <= len(ps) <= GMAXP, ps
    return out


class GluedRows:
    """PB.7C (PACKED_GLUED_DYNAMIC=on): ``mesh_partition(glued_slices(table, starts, width), SP)`` in ONE prepared
    program whose pieces are per-run values (every SP row's, each chip reads its own row's): no program a layout (the
    slices and the concat of tt/rope.glued_slices are keyed on each piece's rows). The same page copies (the table's
    rows, whole pages), one program for the mesh's SP rows (each its own row index, frozen)."""

    def __init__(self, mesh, table: ttnn.Tensor, n: int):
        self.mesh = mesh
        self.sp, self.tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
        self.n = int(n)
        self.R = self.n // self.sp
        assert self.R * self.sp == self.n, (n, self.sp)
        self.width = int(table.shape[-1])
        self.dtype, self.layout = table.dtype, table.layout
        tile = table.layout == ttnn.TILE_LAYOUT
        self.unit = 32 if tile else 1
        self.ppu = self.width // 32 if tile else 1
        self.page = (
            ttnn.tile_size(table.dtype) if tile else self.width * {ttnn.bfloat16: 2, ttnn.float32: 4}[table.dtype]
        )
        assert self.R % self.unit == 0, (self.R, self.unit)
        self.batch = max(1, BATCH_BYTES // (-(-self.page // 64) * 64))
        self._nplans = {}  # NC.7: tables a call -> the native plan

    def _out(self) -> ttnn.Tensor:
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.R, self.width]), self.dtype, self.layout, self.mesh, DRAM
        )

    def _values(self, tables, starts) -> list:
        for table in tables:
            assert tuple(table.shape)[-1] == self.width and table.dtype == self.dtype and table.layout == self.layout
            for s, k in starts:
                assert int(s) >= 0 and int(s) + int(k) <= int(table.shape[-2]), (s, k, table.shape)
        vals = []
        for ps in glued_pieces(starts, self.n, self.sp, self.unit):
            w = [len(ps)]
            for s0, cnt, dd in ps:
                assert cnt < 65536 and dd < 65536, (cnt, dd)
                w += [int(s0), int(cnt) | (int(dd) << 16)]
            vals += w + [0] * (GWORDS - len(w))
        return vals

    def many(self, tables, starts) -> list:
        """NC.7: every table's rows of the pieces ``starts`` in ONE native program (the tables of one geometry: the
        RoPE cos and sin) -> a new tensor a table, each the bytes ``__call__`` makes for it."""
        tables = list(tables)
        vals = self._values(tables, starts)
        outs = [self._out() for _ in tables]
        if getattr(self, "_nplans", None) is None:  # (DS41-353: a held instance from before a reload)
            self._nplans = {}
        plan = self._nplans.get(len(tables))
        if plan is None:
            from .page_copy import K_GLUED_ROWS, native_plan

            ct = [self.page, self.ppu, self.batch, NCORES, GWORDS, len(tables)]
            plan = self._nplans[len(tables)] = native_plan(self.mesh, K_GLUED_ROWS, ct)
        io = []
        for t, o in zip(tables, outs):
            io += [t, o]
        ttnn.bringup.ds41.chunk_program(io, plan, vals)
        return outs

    def __call__(self, table: ttnn.Tensor, starts) -> ttnn.Tensor:
        return self.many([table], starts)[0]


_GBY: dict = {}  # (id(mesh), table shape, dtype, layout, n) -> (mesh, GluedRows)


def glued_rows(table: ttnn.Tensor, starts, n: int) -> ttnn.Tensor:
    """PACKED_GLUED_DYNAMIC=on: each chip its SP row's rows of the glued pieces ``starts`` of ``table`` (n rows
    together) -> [1, 1, n / SP, width] in the table's dtype / layout (a new tensor)."""
    mesh = table.device()
    key = (id(mesh), tuple(table.shape), table.dtype, table.layout, int(n))
    hit = _GBY.get(key)
    if hit is None or hit[0] is not mesh:
        hit = _GBY[key] = (mesh, GluedRows(mesh, table, n))
    return hit[1](table, starts)


def glued_rows_many(tables, starts, n: int) -> list:
    """NC.7: ``[glued_rows(t, starts, n) for t in tables]`` in ONE program when the tables share a geometry (the RoPE
    cos and sin: tt/rope.py, tt/compressor.py); each output the bytes glued_rows makes for its table."""
    tables = list(tables)
    t0 = tables[0]
    same = all(tuple(t.shape) == tuple(t0.shape) and t.dtype == t0.dtype and t.layout == t0.layout for t in tables[1:])
    if not same or len(tables) > 2:
        return [glued_rows(t, starts, n) for t in tables]
    mesh = t0.device()
    key = (id(mesh), tuple(t0.shape), t0.dtype, t0.layout, int(n))
    hit = _GBY.get(key)
    if hit is None or hit[0] is not mesh:
        hit = _GBY[key] = (mesh, GluedRows(mesh, t0, n))
    return hit[1].many(tables, starts)
