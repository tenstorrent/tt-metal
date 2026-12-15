# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-S F-4 (SERVE_SPEC_DESIGN.md s1): the draft-ring prefill hook that flushes at EVERY chunk end.

``draft_hook.DraftPrefillHook`` feeds the ring only at the LAST chunk.  ``driver.prefill_forward(on_chunk=...)`` snapshots prefix-cache records after every chunk (``sp4.chunk_body``: ``tap.end_chunk()`` first, ``on_chunk`` after), so
with the one-shot hook an intermediate record would carry a ring whose DLEN is far behind the record position.  Here each chunk end appends the rows the ring does not hold yet (continuing from DLEN when the window overlaps the
ring, else a cold start at the window's first row: keys older than ``n - window`` are outside every later block's window), so a snapshot always sees DLEN == the chunk end.  The base file is untouched (K-E owns it).
"""

from __future__ import annotations

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.draft_hook import DraftPrefillHook


class DraftChunkHook(DraftPrefillHook):
    def end_chunk(self) -> None:
        ci, user = self._ci, self._binding.user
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
