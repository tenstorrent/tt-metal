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
import time

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.draft_hook import DraftPrefillHook

TAIL_ONLY_ENV = "QWEN4_DRAFT_HOOK_TAIL_ONLY"  # '1' = skip the tap read + ring fill of chunks no snapshot / final ring window needs (needs ``set_targets``); default OFF


TRACE_ENV = "QWEN4_PREFILL_TRACE"  # '1' = one 'prefill trace' log line per chunk (phase seconds); default OFF


def trace() -> bool:
    return os.environ.get(TRACE_ENV, "0") == "1"


TAIL_FILE = "/tmp/qwen4_tail_only"  # measurement only: with QWEN4_PREFILL_TRACE=1 the existence of this file turns tail-only on per request (one boot measures both modes)


def tail_only() -> bool:
    return os.environ.get(TAIL_ONLY_ENV, "0") == "1" or (trace() and os.path.exists(TAIL_FILE))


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
        self._tr = dict(sync=0.0, read=0.0, tap=0.0, acc=0.0, flush=0.0, t0=time.perf_counter()) if trace() else None

    def a(self, li: int, block) -> None:
        if self._skip:
            return
        tr = self._tr
        if tr is None:
            return super().a(li, block)
        sync = getattr(self, "sync", None)
        t0 = time.perf_counter()
        if sync is not None:
            sync()  # trace only: drain the device queue so the read below is the pure device-to-host transfer
        t1 = time.perf_counter()
        super().a(li, block)
        tr["sync"] += t1 - t0
        tr["read"] += time.perf_counter() - t1

    def g(self, li: int, xf) -> None:
        if self._skip or not self.gathered:
            return
        tr = self._tr
        if tr is None:
            return super().g(li, xf)
        if (
            self.device
        ):  # D-800: nothing is read back, so there is no drain to time (and no queue stall to take): the phase is the slice launch
            t0 = time.perf_counter()
            super().g(li, xf)
            tr["tap"] += time.perf_counter() - t0
            return
        sync = getattr(self, "sync", None)
        t0 = time.perf_counter()
        if sync is not None:
            sync()  # trace only: drain the queue so the read below is the pure device-to-host transfer
        t1 = time.perf_counter()
        super().g(li, xf)
        tr["sync"] += t1 - t0
        tr["read"] += time.perf_counter() - t1

    def end_chunk(self) -> None:
        ci, user, tr = self._ci, self._binding.user, self._tr
        if self._skip:
            r = self._reqs[user]
            r["n"] += ci.chunk.n_real
            r["rows"], r["first"] = None, r["n"]
            self._emit(ci, tr, skipped=True)
            return
        t0 = time.perf_counter()
        super().end_chunk()  # accumulates the rolling window; flushes and forgets the request at the last chunk
        t1 = time.perf_counter()
        if not ci.chunk.last and not self.device:
            self._flush(user, self._reqs[user])
        if tr is not None:
            if (
                self.device
            ):  # D-800: the base call IS the flush (the tap slices -> ring programs); the bookkeeping is the rest
                tr["acc"], tr["flush"] = time.perf_counter() - t1, t1 - t0
            else:
                tr["acc"], tr["flush"] = t1 - t0, time.perf_counter() - t1
            tr["last_flush"] = ci.chunk.last
        self._emit(ci, tr)

    def _emit(self, ci, tr, skipped=False) -> None:
        if tr is not None:
            self.log(
                f"  prefill trace hook chunk={ci.chunk.index} [{ci.chunk.start},{ci.chunk.end}) skipped={int(skipped)} "
                f"sync={tr['sync']:.3f} read={tr['read']:.3f} tap={tr['tap']:.3f} acc={tr['acc']:.3f} flush={tr['flush']:.3f} "
                f"in_body={time.perf_counter() - tr['t0']:.3f} (flush incl. in acc on the last chunk)"
            )

    def _flush(self, user: int, r: dict) -> None:
        if self.device:  # D-800: no host window to rebase (the chunk's own device taps are the rows the ring needs)
            return DraftPrefillHook._flush(self, user, r)
        n, first = r["n"], r["first"]
        dl = int(self.dr.dlen[user])
        if (
            max(first, n - self.window) < dl <= n
        ):  # an earlier chunk's flush already holds part of the window: feed the rest
            r = dict(r, rows=r["rows"][:, dl - first :], first=dl)
        super()._flush(user, r)
