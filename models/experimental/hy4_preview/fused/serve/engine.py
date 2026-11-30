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

import random
import time
from typing import NamedTuple, Protocol, Sequence

from models.experimental.hy4_preview.fused.serve.config import ServeConfig


class Block(NamedTuple):
    """A conversation's rows of one decode pass (fused/mtp/plan.py: a verify block). ``rows[0]`` runs the last
    committed token ``token`` at ``position`` P; ``rows[j]`` runs ``drafts[j - 1]``, the draft of the token at
    P + j, at position P + j (visible length P + j + 1). len(rows) == 1 + len(drafts); a block of one row is a
    plain decode step. All rows are bound to the conversation's frames (the tables). ``want``: the drafts the
    conversation's next block can use (its rows in the layout - 1); a pass in which no block wants any needs no
    draft pass behind it. ``start``: the position of the request's first decode pass (its last prompt token's):
    the drafter has an entry of its own for the positions from there on only (the prompt below it came from the
    prefill stack, which does not run the drafter's layer). ``last``: the last position the request may run
    (start + max_new - 1; -1: not given): an engine that walks the blocks on the device (BoardEngine.walk) idles a
    row beyond it, as the loop's cut of ``rows`` does; such an engine also takes the block's rows in the LAYOUT to be
    rows[0] .. rows[0] + want."""

    rows: tuple
    token: int
    position: int
    drafts: tuple = ()
    want: int = 0
    start: int = 0
    last: int = -1


class BlockResult(NamedTuple):
    """What a pass did for one block. ``accepted``: a, the leading drafts that were right (drafts[j] == the model's
    token after row j). ``tokens``: the a + 1 tokens the pass commits, at positions P + 1 .. P + a + 1 (row j's
    greedy token for j = 0 .. a); the conversation's next block starts at P + a + 1 with tokens[-1].
    ``drafts``: the drafter's tokens behind tokens[-1] (positions P + a + 2, ..), as many as the block wanted or
    fewer (0: none: the next block is one row). The cache rows the pass wrote at P + a + 1 .. P + len(rows) - 1 are STALE: nothing
    reads them (every reader is bounded by its row's visible length) and the next block rewrites them."""

    accepted: int
    tokens: tuple
    drafts: tuple = ()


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

    # ---- optional: verify blocks (an engine that has them says so with ``max_block`` > 1) --------------------------
    # max_block: int      rows a block may have (fused/mtp/plan.py MAX_WIDTH: 4)
    # def decode_blocks(self, blocks: Sequence[Block]) -> list[BlockResult]
    #     One pass of blocks: every row of every block is a row of the pass (disjoint, at most ``rows`` in all); the
    #     tables bind every row of a block to the block's conversation. Returns a BlockResult per block, in order.
    # def pass_cost(self, live_rows: int) -> float
    #     Seconds of a pass with that many rows in use: what the scheduler weighs a further row against.


class EmulatedEngine:
    """Sleeps for the measured cost of each operation (``ServeConfig``) and returns ids of a fixed text.

    A sleep ends at the operation's start + cost, so the Python inside an operation does not lengthen it; what the
    loop does between two operations is the loop's own time. ``clock`` / ``sleep`` can be replaced (tests)."""

    SPIN_S = 0.0005

    def __init__(self, cfg: ServeConfig, filler_ids: Sequence[int] = (0,), eos_id: int | None = None):
        self.cfg = cfg
        self.rows, self.chunk = cfg.rows, cfg.chunk
        self.grid = cfg.grid or cfg.chunk  # a prefill pass starts at a multiple of it (set_grid changes it)
        assert (
            cfg.rows in (8, 16) or not cfg.pass_rows
        ), "the measured pass model is for the 8-row and the 16-row program"
        self.filler = list(filler_ids)
        self.eos_id = eos_id
        self._cursor = [7919 * r % len(self.filler) for r in range(max(cfg.rows, 16))]
        self.busy_s = {"prefill": 0.0, "decode": 0.0, "copy": 0.0, "tables": 0.0}
        self.count = {"prefill": 0, "decode": 0, "copy_in": 0, "copy_out": 0, "copy_pool": 0, "tables": 0}
        self.frames_copied = 0
        self._last_end = 0.0
        self.late_s = 0.0  # how much later than start + cost the operations ended, in all
        self.tables_written = None
        # verify blocks: the accepted drafts of a block of depth 3 drawn per block from the measured histogram
        self.max_block = cfg.block_max
        self._rng = random.Random(cfg.accept_seed)
        self._hist = cfg.hist()
        self.rows_in_passes = 0  # live rows over all decode passes
        self.block_rows = {}  # rows of a block -> blocks run
        self.accepted = {}  # (drafts of a block, accepted) -> blocks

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

    def set_grid(self, grid: int) -> None:
        """A prefill pass may start at a multiple of ``grid`` from now on (the scheduler calls it on a cleared store)."""
        assert grid >= 32 and grid % 32 == 0 and self.chunk % grid == 0, grid
        self.grid = int(grid)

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
        assert start % self.grid == 0 and 0 < end - start <= self.chunk and end <= len(ids), (start, end, len(ids))
        self.count["prefill"] += 1
        self._spend("prefill", self.cfg.prefill_cost(start, end))

    def write_tables(self, tables: dict) -> None:
        self.count["tables"] += 1
        self.tables_written = tables
        self._spend("tables", self.cfg.table_write_s)

    def decode_pass(self, steps) -> list:
        assert 0 < len(steps) <= self.rows
        self.count["decode"] += 1
        self.rows_in_passes += len(steps)
        out = []
        for row, _token, _position in steps:
            c = self._cursor[row]
            out.append(self.filler[c])
            self._cursor[row] = (c + 1) % len(self.filler)
        self._spend("decode", self.cfg.decode_cost(len(steps)))
        return out

    def pass_cost(self, live_rows: int) -> float:
        return self.cfg.decode_cost(live_rows)

    def _next(self, row: int) -> int:
        c = self._cursor[row]
        self._cursor[row] = (c + 1) % len(self.filler)
        return self.filler[c]

    def decode_blocks(self, blocks) -> list:
        """A pass of verify blocks. The text is the filler's, in order, whatever was accepted; how many drafts of a
        block are right is drawn: a block of k drafts accepts min(k, d), d the accepted count of a depth-3 block
        drawn from the measured histogram (an anchor a block: consecutive blocks are drawn independently)."""
        live = sum(len(b.rows) for b in blocks)
        seen = [r for b in blocks for r in b.rows]
        assert 0 < live <= self.rows and len(set(seen)) == live, (live, self.rows)
        self.count["decode"] += 1
        self.rows_in_passes += live
        out, drafting, stepping = [], False, False
        for b in blocks:
            k = len(b.drafts)
            assert len(b.rows) == 1 + k <= self.max_block, (len(b.rows), k, self.max_block)
            d = self._rng.choices((0, 1, 2, 3), weights=self._hist)[0]
            a = min(k, d)
            tokens = tuple(self._next(b.rows[0]) for _ in range(a + 1))
            self.block_rows[1 + k] = self.block_rows.get(1 + k, 0) + 1
            self.accepted[(k, a)] = self.accepted.get((k, a), 0) + 1
            n = min(b.want, self.max_block - 1)
            if self.cfg.chain_whole and a < k:  # (the device: the chain is the block's LAST row's)
                n = min(n, 1)
            drafts = (0,) * n  # (ids of no use: the text is the filler's)
            drafting = drafting or b.want > 0 or (self.cfg.draft_always and self.max_block > 1)
            stepping = stepping or b.want > 1
            out.append(BlockResult(a, tokens, drafts))
        cost = self.cfg.decode_cost(live) + (self.cfg.draft_pass_s if drafting else 0.0)
        self._spend("decode", cost + (self.cfg.step_pass_s if stepping else 0.0))
        return out
