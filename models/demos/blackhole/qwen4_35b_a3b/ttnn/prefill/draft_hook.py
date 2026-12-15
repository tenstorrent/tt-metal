# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill-side fill of the DFlash2 draft ring (K-E phase 2), HOST-FEED variant, default OFF.

Same three hook calls as ``g0_tap.G0Tap`` (``sp4.chunk_body``: ``begin(ci, binding)``, ``a(li, block)`` after layer li's ``hc_read("attn")``, ``b`` unused, ``end_chunk()``), so it is armed the same way: ``ops.g0_tap = DraftPrefillHook(...)``
(``None`` = the schedule is untouched).  Tap k = li - 1 for li in (20, 24, 28, 32, 36) = candidate A of D-706 (``post_next_hc_mix``).

The ring only keeps the trailing window (2048 positions + a 32-row margin), so the hook keeps a rolling host window of the last ``RING_ROWS`` tap rows of the request and, at the LAST chunk, feeds it to the drafter in 32-row slices
(``Drafter.prefill_rows``: ring-write layout 2, ~10 programs per slice).  Cases at that flush (the window starts at ``f`` = max(first row kept, ``n - 2048``): anything older is outside every later block's window):
  * ``f == drafter DLEN`` (a hit restored the record at exactly ``f``, or a short prompt from 0)  -> continue;
  * otherwise (cold request, or a record further than 2048 behind: stale)                          -> ``start_lane(u, f, None)`` (empty ring, ``lo = f``), then fill.
A resumed prefill (``start`` > 0, record restored through ``DraftCarry``) feeds only its own chunks' rows.  Cost on the real mesh needs the SP4 all-gather of the five taps (the read is per device: ``read_all`` concatenates the K devices' row blocks
like ``G0Tap``); this variant is validated on ttsim with host-fed rows.
"""

from __future__ import annotations

import torch

TAPS = (19, 23, 27, 31, 35)
WINDOW, MARGIN, SLICE = 2048, 32, 32


class DraftPrefillHook:
    def __init__(self, drafter, read_all, to_device, taps=TAPS, window=WINDOW, log=lambda s: print(s, flush=True)):
        """``read_all(t)`` -> host ``[1, C, n_pad, H]`` of a mesh tensor (like ``G0Tap``); ``to_device(rows [5, 1, 32, H] bf16)`` -> the drafter's ``taps`` tensor."""
        self.dr, self.read_all, self.to_device, self.taps, self.log = drafter, read_all, to_device, tuple(taps), log
        self.window, self.ring_rows = (
            int(window),
            int(window) + SLICE,
        )  # the served 2048 (+ the 32-row margin); the sim fixture uses a small ring
        self._slot = {k: i for i, k in enumerate(self.taps)}
        self._reqs: dict = {}  # user -> dict(start, n, rows [5, <= RING_ROWS + chunk, H] bf16)
        self._ci = self._binding = self._cur = None

    def begin(self, ci, binding) -> None:
        user, start = binding.user, ci.chunk.start
        r = self._reqs.get(user)
        if start == 0 or r is None:
            r = self._reqs[user] = dict(first=start, n=start, rows=None)
        elif r["n"] != start:
            raise RuntimeError(f"draft hook: user {user} chunk starts at {start}, {r['n']} rows seen")
        self._ci, self._binding, self._cur = ci, binding, [None] * len(self.taps)

    def a(self, li: int, block) -> None:
        s = self._slot.get(li - 1)
        if s is None:
            return
        x = self.read_all(block)  # [1, C, n_pad, H]
        n_real = self._ci.chunk.n_real
        if x.dim() != 4 or x.shape[0] != 1 or x.shape[2] < n_real:
            raise RuntimeError(f"draft hook A@L{li}: read {tuple(x.shape)}, chunk has {n_real} real rows")
        self._cur[s] = x[0, 0, :n_real].to(torch.bfloat16).clone()

    def b(self, li: int, R) -> None:
        pass

    def end_chunk(self) -> None:
        ci, user = self._ci, self._binding.user
        r = self._reqs[user]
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

    def _flush(self, user: int, r: dict) -> None:
        n, rows, first = r["n"], r["rows"], r["first"]
        f = max(first, n - self.window)  # rows older than n - WINDOW are outside every future block's window
        dr = self.dr
        if int(dr.dlen[user]) != f:
            dr.start_lane(user, f, None)  # cold: empty ring starting at f
        pos, off, H = f, f - first, rows.shape[2]
        while pos < n:
            nr = min(SLICE, n - pos)
            blk = torch.zeros(len(self.taps), 1, SLICE, H, dtype=torch.bfloat16)
            blk[:, 0, :nr] = rows[:, off : off + nr]
            dr.prefill_rows(self.to_device(blk), user, pos, nr)
            pos, off = pos + nr, off + nr
        self.log(f"  draft hook: user {user} ring filled positions {f}..{n} (dlen {int(dr.dlen[user])})")
