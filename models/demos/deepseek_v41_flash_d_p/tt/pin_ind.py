# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace (post-rel8 item 2, coordinator 12-04): the window caches' snapshot PIN written by INDIRECT copies, so a chunk that
writes it (the APC's tip tap: tt/halo_tap.arm points every pin at the prompt's tip inside the final chunk; or the pulled-back pin at
max_seq - chunk) can be traced and replayed at another start / end / pin position.

Today ``TtWindowCache._pin_put`` copies the pin rows [pin_at - 128, pin_at) with ttnn.slice + slice_write at host offsets (WindowRing.put):
a capture bakes them. Here (PONE_P_TRACE_PIN=1, default off: nothing changes):
  * a per-mesh PIN TABLE (uint32 [1, 64] on the device, the table of P's indirect PageCopy, tt/indirect.py) holds the chunk's pin pieces,
    written by the host half of every chunk (TtDS41Model.begin_chunk, before a capture / replay) from (start, end, pin_at);
  * the write paths copy their pin pieces with ``PIECES`` PageCopy calls whose (source row, pin row, rows) are Ind values of that table
    (rows 0 moves nothing), while the host bookkeeping (WindowRing.plan) runs as before;
  * the trace key of such a chunk gets "+pin" (runners/adapter._pin_writes), and the host book recomputes the pin's bookkeeping at the
    replay's (start, end, pin_at) instead of shifting the capture's (``book_pin_write``).
Pieces (``pieces``): exactly the plan calls ``_pin_put`` makes, flattened. ``owned``: write_own's per-chip calls (chip q's rows
[q q_rows, (q + 1) q_rows) of the chunk, src row relative to the chip's own rows; every chip runs every piece, the owner's copy is the
valid one, as the per-q puts do); else write()'s one replicated call (src row = chunk offset). CPU-testable (no ttnn at import)."""

from __future__ import annotations

import os

RING = 192  # attention.RING (the pin is a WindowRing)
WINDOW = 128  # attention.WINDOW
PIECES = 3  # 128 pin rows: at most 2 chips' parts (q_rows >= 32 ... a 128-row span over >= 2 chips needs q_rows >= 64) + 1 wrap split
OWN_BASE, REP_BASE, PIN_AT_WORD = (
    0,
    16,
    31,
)  # table words: owned pieces, replicated pieces, the pin position (diagnostics)
TABLE_WORDS = 64


def on() -> bool:
    """PONE_P_TRACE_PIN=1 (default off)"""
    return os.environ.get("PONE_P_TRACE_PIN", "0") == "1"


def _ceil32(x: int) -> int:
    return -(-int(x) // 32) * 32


def span(start: int, end: int, pin_at: int, chunk: int) -> tuple[int, int]:
    """the pin positions [a, b) a chunk [start, end) writes: [max(start, pin_at - 128, 0), min(start + chunk, pin_at, ceil32(end))), empty
    when a >= b (TtWindowCache._pin_put's bounds over the whole chunk)"""
    a = max(int(start), int(pin_at) - WINDOW, 0)
    b = min(int(start) + int(chunk), int(pin_at), _ceil32(end))
    return a, b


def writes(start: int, end: int, pin_at, chunk: int) -> bool:
    if pin_at is None:
        return False
    a, b = span(start, end, pin_at, chunk)
    return a < b


def _split(r: int, p0: int, n: int) -> list:
    """WindowRing.plan's pieces of rows [r, r + n) at positions [p0, p0 + n): one or two (the wrap)"""
    out, p, rr = [], int(p0), int(r)
    while p < p0 + n:
        slot = p % RING
        take = min(RING - slot, p0 + n - p)
        out.append((rr, slot, take))
        p += take
        rr += take
    return out


def pieces(start: int, end: int, pin_at, q_rows: int, n: int, owned: bool) -> list:
    """[(src row, pin row, rows)] of the chunk's pin copies, in _pin_put's call order. ``owned``: write_own's per-chip calls
    _pin_put(own_rm, 0, start + q q_rows, q_rows, end, q); else write()'s _pin_put(kv_rm, 0, start, chunk, end, None), chunk = q_rows n
    """
    if pin_at is None:
        return []
    out = []
    calls = [(start + q * q_rows, q_rows) for q in range(n)] if owned else [(int(start), int(q_rows) * int(n))]
    for p0, rows in calls:
        a = max(p0, int(pin_at) - WINDOW, 0)
        b = min(p0 + rows, int(pin_at), _ceil32(end))
        if a < b:
            out += _split(a - p0, a, b - a)
    return out


def words(start: int, end: int, pin_at, q_rows: int, n: int) -> list:
    """the table's TABLE_WORDS words for a chunk: the owned pieces at OWN_BASE (only where write_own runs: q_rows >= 128 a chip), the
    replicated ones at REP_BASE (each PIECES x 3, zero padded: rows 0), the pin position at PIN_AT_WORD. A layout whose pieces do not fit
    stays zeros (never raises: this runs in every chunk's host half); its write path then finds the table not its own (_pin_ind_ready),
    copies directly, and a capture of it is refused (_pin_direct) [M .46 tbr1024: 1024's owned layout needs 4 pieces, 4 chips of 32].
    """
    w = [0] * TABLE_WORDS
    for base, owned in ((OWN_BASE, True), (REP_BASE, False)):
        if owned and int(q_rows) < WINDOW:
            continue
        ps = pieces(start, end, pin_at, q_rows, n, owned)
        if len(ps) > PIECES:
            continue
        for i, (r, slot, take) in enumerate(ps):
            w[base + 3 * i : base + 3 * i + 3] = [int(r), int(slot), int(take)]
    w[PIN_AT_WORD] = 0 if pin_at is None else int(pin_at)
    return w


def flat(ps: list) -> list:
    """pieces -> the PIECES x 3 words they occupy (zero padded)"""
    v = [int(x) for p in ps for x in p]
    return v + [0] * (3 * PIECES - len(v))


def pin_at_of(st):
    """the pin position of a state's window caches (every pin the same: halo_tap.arm points all of them, the pulled-back pins share
    max_seq - chunk), or None (no pin, or the pins disagree: the direct path, the key refuses)"""
    vals = {
        int(c.pin_at)
        for c in (getattr(st, "window", None) or {}).values()
        if getattr(c, "pin", None) is not None and c.pin_at is not None
    }
    return vals.pop() if len(vals) == 1 else None


class PinTable:
    """one mesh's pin table: uint32 [1, TABLE_WORDS] ROW_MAJOR on every chip (load time, written in place by ``write``)"""

    _BY = {}

    def __init__(self, mesh):
        import torch

        import ttnn

        self.mesh, self._ttnn, self.cur = mesh, ttnn, None
        self.t = ttnn.from_torch(
            torch.zeros(1, TABLE_WORDS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self._copies = {}

    @classmethod
    def of(cls, mesh) -> "PinTable":
        hit = cls._BY.get(id(mesh))
        if hit is None or hit.mesh is not mesh:
            hit = cls._BY[id(mesh)] = cls(mesh)
        return hit

    def write(self, start: int, end: int, pin_at, q_rows: int, n: int) -> list:
        """the host half: this chunk's words (one h2d when they changed; never inside a capture)"""
        import torch

        w = words(start, end, pin_at, q_rows, n)
        if w != self.cur:
            ttnn = self._ttnn
            host = ttnn.from_torch(
                torch.tensor([w], dtype=torch.int64).to(torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            ttnn.copy_host_to_device_tensor(host, self.t)
            self.cur = w
        return w

    def copy(self, src, dst, base: int) -> None:
        """the PIECES indirect copies src rows -> dst (pin) rows of the pieces at table words ``base`` (rows 0: nothing moves)"""
        from .indirect import Ind
        from .page_copy import PageCopy, _geo

        key = (_geo(src), _geo(dst))
        pc = self._copies.get(key)
        if pc is None:
            pc = self._copies[key] = PageCopy(self.mesh, src, dst, 0, table=self.t)
        for i in range(PIECES):
            w = base + 3 * i
            pc(src, dst, Ind(w), Ind(w + 1), Ind(w + 2), 1, 0, 0)
