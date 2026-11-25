# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the one device offers the serving loop (``Engine``), and an emulation of it that holds no device.

Every operation is one atomic, synchronous use of all 32 chips: the scheduler's device thread calls it and
nothing else runs on the device until it returns. The bookkeeping (which frames, which rows) is the host's
(``kv_store.manager.KvStore``); the engine is handed frame pairs and tables, never a conversation.

The real engines behind this later (PLAN.md section 2): ``kv_store/engine.py`` (its ``copy_in`` / ``copy_out``
``KvCopy`` programs, ``sync_tables``), the prefill stack's adapter (``StackPrefill``) and ``fused/model``.
"""

from __future__ import annotations

import time
from typing import Protocol, Sequence

from models.experimental.hy4_preview.fused.serve.config import ServeConfig


class Engine(Protocol):
    rows: int  # decode rows of a pass
    chunk: int  # tokens of a prefill pass (4096)

    def copy_in(self, pairs: Sequence[tuple]) -> None:
        """(pool frame, workbench frame) pairs: the cached prefix of the conversation that is prefilled next."""

    def prefill_pass(self, start: int, end: int, ids) -> None:
        """One chunk pass in the workbench: tokens ``ids[start:end]`` at positions [start, end);
        ``start % chunk == 0`` and ``0 < end - start <= chunk``. The rows [0, start) are in the workbench."""

    def copy_out(self, pairs: Sequence[tuple]) -> None:
        """(workbench frame, pool frame) pairs: the frames the passes wrote."""

    def copy_pool(self, pairs: Sequence[tuple]) -> None:
        """(pool frame, pool frame) pairs: the shared start of a forked conversation."""

    def write_tables(self, tables: dict) -> None:
        """``KvStore.tables()``: the frame tables of the decode rows, after a binding or a mapping changed."""

    def decode_pass(self, steps: Sequence[tuple]) -> list:
        """One pass. ``steps``: (row, input token id, position) for every active row; the row's conversation is
        the one the tables bind it to. Returns the next token id of each step, in order. The pass writes the
        KV row of ``position`` through the table (the pool, not the workbench)."""


class EmulatedEngine:
    """Sleeps for the measured cost of each operation (``ServeConfig``) and returns ids of a fixed text.

    A sleep ends at the operation's start + cost, so the Python inside an operation does not lengthen it; what the
    loop does between two operations is the loop's own time. ``clock`` / ``sleep`` can be replaced (tests)."""

    SPIN_S = 0.0005

    def __init__(self, cfg: ServeConfig, filler_ids: Sequence[int] = (0,), eos_id: int | None = None):
        self.cfg = cfg
        self.rows, self.chunk = cfg.rows, cfg.chunk
        self.filler = list(filler_ids)
        self.eos_id = eos_id
        self._cursor = [7919 * r % len(self.filler) for r in range(cfg.rows)]
        self.busy_s = {"prefill": 0.0, "decode": 0.0, "copy": 0.0, "tables": 0.0}
        self.count = {"prefill": 0, "decode": 0, "copy_in": 0, "copy_out": 0, "copy_pool": 0, "tables": 0}
        self.frames_copied = 0
        self._last_end = 0.0
        self.late_s = 0.0  # how much later than start + cost the operations ended, in all
        self.tables_written = None

    def _spend(self, kind: str, seconds: float) -> None:
        t0 = time.perf_counter()
        if 0.0 < t0 - self._last_end <= self.cfg.absorb_loop_s:
            t0 = self._last_end
        seconds = self.cfg.scaled(seconds)
        end = t0 + seconds
        self._last_end = end
        while True:
            left = end - time.perf_counter()
            if left <= 0:
                break
            # a sleep alone ends late (measured on this host: 2.9 ms after 0.57 s, 0.27 ms after 43 ms): sleep to
            # 10 ms before the end, then to SPIN_S before it, then spin
            if left > 0.02:
                time.sleep(left - 0.01)
            elif left > self.SPIN_S:
                time.sleep(left - self.SPIN_S)
        self.busy_s[kind] += seconds
        self.late_s += max(time.perf_counter() - end, 0.0)

    def copy_in(self, pairs) -> None:
        self.count["copy_in"] += 1
        self.frames_copied += len(pairs)
        self._spend("copy", self.cfg.copy_cost(len(pairs), out=False))

    def copy_out(self, pairs) -> None:
        self.count["copy_out"] += 1
        self.frames_copied += len(pairs)
        self._spend("copy", self.cfg.copy_cost(len(pairs), out=True))

    def copy_pool(self, pairs) -> None:
        self.count["copy_pool"] += 1
        self.frames_copied += len(pairs)
        self._spend("copy", self.cfg.copy_cost(len(pairs), out=False))

    def prefill_pass(self, start: int, end: int, ids) -> None:
        assert start % self.chunk == 0 and 0 < end - start <= self.chunk and end <= len(ids), (start, end, len(ids))
        self.count["prefill"] += 1
        self._spend("prefill", self.cfg.prefill_cost(start, end))

    def write_tables(self, tables: dict) -> None:
        self.count["tables"] += 1
        self.tables_written = tables
        self._spend("tables", self.cfg.table_write_s)

    def decode_pass(self, steps) -> list:
        assert 0 < len(steps) <= self.rows
        self.count["decode"] += 1
        out = []
        for row, _token, _position in steps:
            c = self._cursor[row]
            out.append(self.filler[c])
            self._cursor[row] = (c + 1) % len(self.filler)
        self._spend("decode", self.cfg.decode_pass_s)
        return out
