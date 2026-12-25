# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill-side fill of the DFlash2 draft ring (K-E phase 2), HOST-FEED variant, default OFF.

Same three hook calls as ``g0_tap.G0Tap`` (``sp4.chunk_body``: ``begin(ci, binding)``, ``a(li, block)`` after layer li's ``hc_read("attn")``, ``b`` unused, ``end_chunk()``), so it is armed the same way: ``ops.g0_tap = DraftPrefillHook(...)``
(``None`` = the schedule is untouched).  Tap k = li - 1 for li in (20, 24, 28, 32, 36) = candidate A of D-706 (``post_next_hc_mix``).

The ring only keeps the trailing window (2048 positions + a 32-row margin), so the hook keeps a rolling host window of the last ``RING_ROWS`` tap rows of the request and feeds it to the drafter in
``SLAB``-row slabs (``Drafter.prefill_slab``: ring-write layout 2, ONE program per slab of 32 * ng rows; the default ``SLAB=32`` is the stock 32-row granule of the first fill: one upload + one program per 32 rows, bit-exact; ``QWEN4_DRAFT_HOOK_SLAB=512`` = the batched fill).  Cases at that flush (the window starts at ``f`` = max(first row kept, ``n - 2048``): anything older is outside every later block's window):
  * ``f == drafter DLEN`` (a hit restored the record at exactly ``f``, or a short prompt from 0)  -> continue;
  * otherwise (cold request, or a record further than 2048 behind: stale)                          -> ``start_lane(u, f, None)`` (empty ring, ``lo = f``), then fill.
A resumed prefill (``start`` > 0, record restored through ``DraftCarry``) feeds only its own chunks' rows.  Cost on the real mesh needs the SP4 all-gather of the five taps (the read is per device: ``read_all`` concatenates the K devices' row blocks
like ``G0Tap``); this variant is validated on ttsim with host-fed rows.
"""

from __future__ import annotations

import os

import torch

TAPS = (19, 23, 27, 31, 35)
WINDOW, MARGIN, SLICE = 2048, 32, 32
SLAB = 32  # D-797: rows per ring program; default 32 = the stock 32-row granule path (one upload + one ring program per 32 rows), bit-exact vs ``reference_ring_write``; set QWEN4_DRAFT_HOOK_SLAB=512 for the batched fill (one program per 16 granules, ring PCC 0.999997)
SLAB_ENV = "QWEN4_DRAFT_HOOK_SLAB"  # rows per ring program (a multiple of 32); unset = SLAB, 32 = the stock 32-row granule path (one upload + one ring program per 32 rows)


def slab_rows() -> int:
    return int(os.environ.get(SLAB_ENV, str(SLAB)))


class DraftPrefillHook:
    def __init__(
        self,
        drafter,
        read_all,
        to_device,
        taps=TAPS,
        window=WINDOW,
        log=lambda s: print(s, flush=True),
        read_one=None,
        dev_slice=None,
        dev_free=None,
    ):
        """``read_all(t)`` -> host ``[1, C, n_pad, H]`` of a mesh tensor (like ``G0Tap``); ``to_device(rows [5, 1, 32, H] bf16)`` -> the drafter's ``taps`` tensor.
        ``read_one(gathered)`` -> the host rows of ONE device's ``ag`` seam result (D-799): the gathered block holds every row on every device, so this is the
        same block ``read_all`` assembles from the K pre-gather shards, at 1/K of the transfer; ``None`` = the pre-gather path (``a``).
        ``dev_slice(t, r0, rows)`` (D-800) -> rows ``[r0, r0 + rows)`` of ``t`` as a NEW device tensor of the same dtype / layout, ``dev_free(t)``
        -> release it: the taps then never leave the device (the ring fill runs on ``ttnn.slice`` views of the ``ag`` seam result), so the chunk's
        host cost is the launch only: no 42 MB transfer, no host window, no upload."""
        self.dr, self.read_all, self.to_device, self.taps, self.log = drafter, read_all, to_device, tuple(taps), log
        self.read_one, self.dev_slice, self.dev_free = read_one, dev_slice, dev_free
        self.device = dev_slice is not None
        self.gathered = read_one is not None or self.device
        self.window, self.ring_rows = (
            int(window),
            int(window) + SLICE,
        )  # the served 2048 (+ the 32-row margin); the sim fixture uses a small ring
        self._slot = {k: i for i, k in enumerate(self.taps)}
        self._reqs: dict = {}  # user -> dict(start, n, rows [5, <= RING_ROWS + chunk, H] bf16)
        self._ci = self._binding = self._cur = self._dev = None

    def begin(self, ci, binding) -> None:
        user, start = binding.user, ci.chunk.start
        r = self._reqs.get(user)
        if start == 0 or r is None:
            r = self._reqs[user] = dict(first=start, n=start, rows=None)
        elif r["n"] != start:
            raise RuntimeError(f"draft hook: user {user} chunk starts at {start}, {r['n']} rows seen")
        self._ci, self._binding, self._cur, self._dev = ci, binding, [None] * len(self.taps), [None] * len(self.taps)

    def _base(self, start: int, n_real: int) -> int:
        """D-800: the row the chunk's device taps must start at (``f``), rounded DOWN to a whole tile: the < 32 extra lead rows are
        real rows inside the ring's 32-slot margin (``lo`` is set to the rounded row, so the draft's mask starts at a filled slot).
        """
        n = start + n_real
        f = max(start, n - self.window)
        return f - (f - start) % 32

    def a(self, li: int, block) -> None:
        s = self._slot.get(li - 1)
        if s is None or self.gathered:
            return  # D-799: the gathered block's row of the same tap comes from ``g`` (one device's read)
        x = self.read_all(block)  # [1, C, n_pad, H]
        n_real = self._ci.chunk.n_real
        if x.dim() != 4 or x.shape[0] != 1 or x.shape[2] < n_real:
            raise RuntimeError(f"draft hook A@L{li}: read {tuple(x.shape)}, chunk has {n_real} real rows")
        self._cur[s] = x[0, 0, :n_real].to(torch.bfloat16).clone()

    def g(self, li: int, xf) -> None:
        """D-799: the ``ag`` seam's result (``[1, 1, n_pad, H]`` on EVERY device: the K shards concatenated) -> the same rows ``a`` stores from the K
        pre-gather blocks, read from ONE device.  D-800: with ``dev_slice`` the same rows stay on the device, cut to the span the ring fill can use.
        """
        s = self._slot.get(li - 1)
        if s is None or not self.gathered:
            return
        ci = self._ci
        n_real = ci.chunk.n_real
        if self.device:
            f = self._base(ci.chunk.start, n_real)
            rows = 32 * (-(-n_real // 32)) - (f - ci.chunk.start)  # the chunk's padded rows, from the fill's first row
            if rows < 32 or rows % 32:
                raise RuntimeError(f"draft hook G@L{li}: {rows} rows from {f} for a {n_real}-row chunk")
            if (f - ci.chunk.start) + rows > int(xf.shape[2]):
                raise RuntimeError(
                    f"draft hook G@L{li}: {rows} rows from {f} exceed the {int(xf.shape[2])}-row seam block of a {n_real}-row chunk"
                )
            self._dev[s] = self.dev_slice(xf, f - ci.chunk.start, rows)
            return
        x = self.read_one(xf)
        if x.dim() != 4 or x.shape[0] != 1 or x.shape[2] < n_real:
            raise RuntimeError(f"draft hook G@L{li}: read {tuple(x.shape)}, chunk has {n_real} real rows")
        self._cur[s] = x[0, 0, :n_real].to(torch.bfloat16).clone()

    def b(self, li: int, R) -> None:
        pass

    def end_chunk(self) -> None:
        ci, user = self._ci, self._binding.user
        r = self._reqs[user]
        if (
            self.device
        ):  # D-800: no host window: the chunk's rows are already device tensors, and the fill is PER CHUNK (the last chunk's
            if any(
                c is None for c in self._dev
            ):  # own taps cannot rebuild a 2048-row window: the rows live in this chunk only)
                raise RuntimeError(
                    f"draft hook: user {user} chunk {ci.chunk.index}: taps {[k for k, c in zip(self.taps, self._dev) if c is None]} never seen"
                )
            r["n"] = ci.chunk.start + ci.chunk.n_real
            self._flush(user, r)
            if ci.chunk.last:
                del self._reqs[user]
            return
        if any(c is None for c in self._cur):
            raise RuntimeError(
                f"draft hook: user {user} chunk {ci.chunk.index}: taps {[k for k, c in zip(self.taps, self._cur) if c is None]} never seen"
            )
        rows = torch.stack(self._cur)  # [5, n_real, H]
        r["rows"] = rows if r["rows"] is None else torch.cat([r["rows"], rows], dim=1)
        r["n"] += ci.chunk.n_real
        if (
            r["rows"].shape[1] > self.ring_rows + SLICE
        ):  # keep a bounded window; r["first"] = the position of rows[:, 0]
            cut = r["rows"].shape[1] - self.ring_rows
            r["rows"], r["first"] = r["rows"][:, cut:].clone(), r["first"] + cut
        if ci.chunk.last:
            self._flush(user, r)
            del self._reqs[user]

    def _slab(self) -> int:
        slab = min(
            slab_rows(), (int(self.dr.cfg.ring_slots) // 32) * 32
        )  # D-797: a slab's slots are distinct ring tiles
        if slab < 32 or slab % 32:
            raise ValueError(f"{SLAB_ENV}={slab}: a multiple of 32, >= 32")
        return slab

    def _wins(self, f: int, n: int) -> list:
        """The ring-fill plan from row ``f`` to row ``n``: contiguous slabs (the host read and the device-tap path share it, so the
        two paths write the same positions with the same widths)."""
        slab = self._slab()
        L = n - f
        if (
            L <= slab
        ):  # the whole window in ONE slab, padded to whole tiles: < 32 garbage rows, inside the ring's 32-slot margin
            return [(f, 32 * (-(-L // 32)))]
        wins, p = (
            [],
            f,
        )  # contiguous full slabs, then ONE last slab that ends exactly at n (padded < 32 rows inside the margin): a slab's
        while n - p > slab:  # padded rows at positions >= n would alias real window slots if the slab did not end at n
            wins.append((p, slab))
            p += slab
        wins.append((p, 32 * (-(-(n - p) // 32))))
        return wins

    def _flush(self, user: int, r: dict) -> None:
        if self.device:
            return self._flush_dev(user)
        n, rows, first = r["n"], r["rows"], r["first"]
        f = max(first, n - self.window)  # rows older than n - WINDOW are outside every future block's window
        dr = self.dr
        if int(dr.dlen[user]) != f:
            dr.start_lane(user, f, None)  # cold: empty ring starting at f
        H = rows.shape[2]
        wins = self._wins(f, n)
        for pos, wide in wins:
            nr = min(wide, n - pos)
            blk = torch.zeros(len(self.taps), 1, wide, H, dtype=torch.bfloat16)
            off = pos - first
            blk[:, 0, :nr] = rows[:, off : off + nr]
            if wide == 32:
                dr.prefill_rows(self.to_device(blk), user, pos, nr)
            else:  # one per-tap tensor per slab: ``cat_taps``'s tile-column view is only the concat for ONE 32-row tile row
                dr.prefill_slab(
                    [self.to_device(blk[t : t + 1]) for t in range(len(self.taps))], user, pos, nr, wide // 32
                )
        self.log(f"  draft hook: user {user} ring filled positions {f}..{n} (dlen {int(dr.dlen[user])})")

    def _flush_dev(self, user: int) -> None:
        """D-800: fill the ring from the chunk's OWN device taps: every plan row lies in this chunk, because each chunk end appends the rows
        the ring does not hold yet (the chunk hook) and the last chunk's window is ``[max(start, n - window), n)``.  ``ttnn.slice`` views keep
        the values (same rows, same bf16, same layout) the host path uploads, so the ring's contents are the host path's.
        """
        ci = self._ci
        start, n_real = ci.chunk.start, ci.chunk.n_real
        n = start + n_real
        f = self._base(start, n_real)
        dr = self.dr
        try:
            if int(dr.dlen[user]) != f:
                dr.start_lane(user, f, None)  # cold: empty ring starting at f (the ring was behind the window)
            dl = int(dr.dlen[user])
            if dl >= n:
                return
            first = dl
            for pos, wide in self._wins(dl, n):
                nr = min(wide, n - pos)
                taps = [self._slab_tap(t, pos - f, wide) for t in self._dev]
                if (
                    wide == 32
                ):  # the stock 32-row granule (SLAB=32 escape / a <= 32-row window): ``prefill_rows`` wants the stacked [5, 1, 32, H] form
                    dr.prefill_rows(self._stack(taps), user, pos, nr)
                else:
                    dr.prefill_slab(taps, user, pos, nr, wide // 32)
            self.log(f"  draft hook: user {user} ring filled positions {first}..{n} (dlen {int(dr.dlen[user])})")
        finally:
            if self.dev_free is not None:
                for t in self._dev:
                    if t is not None:
                        try:
                            self.dev_free(t)
                        except Exception:  # a free that fails must not mask the fill's own error
                            pass
            self._dev = [None] * len(self.taps)

    def _slab_tap(self, t, off: int, wide: int):
        if off == 0 and wide == t.shape[2]:
            return t  # the whole clone is the slab: no view op
        return self.dev_slice(t, off, wide)

    def _stack(self, taps):
        """D-800 + SLAB=32: the stacked ``[5, 1, 32, H]`` form ``prefill_rows`` takes (device: ``ttnn.concat(taps, dim=0)``; host test twin:
        ``torch.cat``).  Set by the arming (``hook.stack``); unset = the per-tap list (the slab path only)."""
        stack = getattr(self, "stack", None)
        return taps if stack is None else stack(taps)
