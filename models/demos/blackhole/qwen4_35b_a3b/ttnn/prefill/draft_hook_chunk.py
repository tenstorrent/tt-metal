# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-S F-4 (SERVE_SPEC_DESIGN.md s1): the draft-ring prefill hook that flushes at EVERY chunk end.

``draft_hook.DraftPrefillHook`` feeds the ring only at the LAST chunk.  ``driver.prefill_forward(on_chunk=...)`` snapshots prefix-cache records after every chunk (``sp4.chunk_body``: ``tap.end_chunk()`` first, ``on_chunk`` after), so
with the one-shot hook an intermediate record would carry a ring whose DLEN is far behind the record position.  Here each chunk end appends the rows the ring does not hold yet (continuing from DLEN when the window overlaps the
ring, else a cold start at the window's first row: keys older than ``n - window`` are outside every later block's window), so a snapshot always sees DLEN == the chunk end.  The base file is untouched (K-E owns it).
"""

from __future__ import annotations

import bisect
import os

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.draft_hook import DraftPrefillHook

TAIL_ONLY_ENV = "QWEN4_DRAFT_HOOK_TAIL_ONLY"  # '1' = skip the tap read + ring fill of chunks no snapshot / final ring window needs (needs ``set_targets``); default OFF


def tail_only() -> bool:
    return os.environ.get(TAIL_ONLY_ENV, "0") == "1"


class DraftChunkHook(DraftPrefillHook):
    """``set_targets(user, ends)`` (the request's record positions + its length n, from the adapter) arms the tail-only mode for that user's NEXT request: a chunk (s, e] is only read / flushed when
    it overlaps the ring window [t - ring_rows, t) of the first target t >= e (the ring a snapshot at t or the decode at n sees).  Users without targets, or flag off: every chunk, as before.
    Skipped chunks still advance the request's row count (rows dropped, contiguity kept: the next needed chunk starts a fresh window, i.e. the existing cold ``start_lane`` path).
    """

    def set_targets(self, user: int, ends) -> None:
        t = getattr(self, "_targets", None)
        if t is None:
            t = self._targets = {}
        if ends and tail_only():
            t[user] = sorted(set(int(e) for e in ends))
        else:
            t.pop(user, None)

    def _needed(self, user: int, ci) -> bool:
        ts = getattr(self, "_targets", {}).get(user)
        if not ts or ci.chunk.last:
            return True
        i = bisect.bisect_left(ts, ci.chunk.end)
        return i >= len(ts) or ci.chunk.end > ts[i] - self.ring_rows

    def begin(self, ci, binding) -> None:
        super().begin(ci, binding)
        self._skip = not self._needed(binding.user, ci)

    def a(self, li: int, block) -> None:
        if not self._skip:
            super().a(li, block)

    def end_chunk(self) -> None:
        ci, user = self._ci, self._binding.user
        if self._skip:
            r = self._reqs[user]
            r["n"] += ci.chunk.n_real
            r["rows"], r["first"] = None, r["n"]
            return
        super().end_chunk()  # accumulates the rolling window; flushes and forgets the request at the last chunk
        if not ci.chunk.last:
            self._flush(user, self._reqs[user])

    def _flush(self, user: int, r: dict) -> None:
        n, first = r["n"], r["first"]
        dl = int(self.dr.dlen[user])
        if (
            max(first, n - self.window) < dl <= n
        ):  # an earlier chunk's flush already holds part of the window: feed the rest
            r = dict(r, rows=r["rows"][:, dl - first :], first=dl)
        super()._flush(user, r)
