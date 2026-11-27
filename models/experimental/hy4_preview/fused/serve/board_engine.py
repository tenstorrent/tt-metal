# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``engine.Engine`` on the device: the six operations of the serving loop on
``fused/model/prefill_decode_model.py`` ``PrefillDecodeModel(pool_frames=)`` (the prefill stack in a workbench, the
fused decode model on a pool of frames through frame tables).

    engine = BoardEngine.open(layers=78, max_positions=262144, pool_frames="auto", ...)   # on the thread that owns the device
    sched = Scheduler(cfg, engine, eos_id=...)       # the store's size and the longest context come from the engine
    ...
    engine.close()                                   # the same thread

Every operation returns after the device has finished it. Nothing here imports ttnn before ``open`` (the serving
loop's modules stay importable without it).
"""

from __future__ import annotations

import os
import time
from typing import Sequence


class BoardEngine:
    def __init__(self, model, clock=None):
        """model: a PrefillDecodeModel in the workbench + pool form. clock: the host calls of a decode pass timed
        one by one (pass_clock.PassClock, shown by /stats as ``pass_clock``); None: HY4_PASS_CLOCK=1."""
        assert getattr(model, "pooled", False), "PrefillDecodeModel(pool_frames=): the workbench + pool form"
        self.model = model
        if clock is None:
            clock = os.environ.get("HY4_PASS_CLOCK", "0") == "1"
        self.clock = getattr(model, "_pass_clock", None)  # (one clock a model: a second engine on it shares it)
        if clock and self.clock is None:
            from models.experimental.hy4_preview.fused.serve.pass_clock import PassClock

            self.clock = model._pass_clock = PassClock().install(model)
        self.rows, self.chunk = model.rows, model.prefill_chunk
        self.grid = int(model.prefill_grid)  # a prefill pass starts at a multiple of it (the scheduler's restart grid)
        self.pool_frames = model.pool_frames  # frames of 8,192 positions the store manages
        self.bench_frames = model.bench_frames
        self.max_context = model.max_positions  # prompt + output of one conversation
        self.busy_s = {"prefill": 0.0, "decode": 0.0, "copy": 0.0, "tables": 0.0}
        self.count = {
            "prefill": 0, "decode": 0, "copy_in": 0, "copy_out": 0, "copy_pool": 0, "tables": 0, "tables_skipped": 0,
        }  # fmt: skip
        self.frames_copied = 0
        self.late_s = 0.0
        self.last = {}  # operation -> seconds of its last call
        self._written = [[] for _ in range(self.rows)]  # the rows' frames as the device's tables hold them
        self.tables_written = None
        self.rows_in_passes = 0
        self.block_rows, self.accepted = {}, {}  # blocks by their rows; by (drafts, drafts accepted)
        self._cost = None

    def set_grid(self, grid: int) -> None:
        """A prefill pass may start at a multiple of ``grid`` from now on: PrefillDecodeModel.prefill_grid (the
        stack's ONE trace takes a chunk from any 32-row tile; the grid is the host's rule) and this engine's. On the
        thread that owns the device (the scheduler calls it there, on a cleared store)."""
        grid = int(grid)
        assert grid >= 32 and grid % 32 == 0 and self.chunk % grid == 0, f"prefill_grid {grid}"
        self.model.prefill_grid = grid
        self.grid = grid

    @classmethod
    def open(cls, **kwargs) -> "BoardEngine":
        """Open the mesh and build the model (PrefillDecodeModel.open's arguments; pool_frames defaults to "auto")."""
        from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel

        kwargs.setdefault("pool_frames", "auto")
        clock = kwargs.pop("pass_clock", None)
        sync = kwargs.pop("sync_before_read", None)  # (DecodeModel.sync_before_read: the wait releases the lock)
        spin = kwargs.pop("spin_wait", None)  # (serve/spin_wait.py: the host busy for most of a pass's wait)
        engine = cls(PrefillDecodeModel.open(**kwargs), clock=clock)
        if sync is not None:
            engine.model.dm.sync_before_read = bool(sync)
        if spin:
            from models.experimental.hy4_preview.fused.serve.spin_wait import SpinWait

            engine.model.dm.spin = SpinWait()
        return engine

    def close(self) -> None:
        self.model.close()

    def _spent(self, kind: str, name: str, t0: float) -> None:
        seconds = time.perf_counter() - t0
        self.busy_s[kind] += seconds
        self.count[name] += 1
        self.last[name] = seconds
        if self.clock is not None and name == "decode":
            self.clock.in_decode = False
            self.clock.s["pass"] = self.clock.s.get("pass", 0.0) + seconds
            self.clock.n["pass"] = self.clock.n.get("pass", 0) + 1

    # ---- the six operations --------------------------------------------------------------------------------------
    def copy_in(self, pairs: Sequence[tuple]) -> None:
        t0 = time.perf_counter()
        self.model.copy_in(pairs)
        self.frames_copied += len(pairs)
        self._spent("copy", "copy_in", t0)

    def copy_out(self, pairs: Sequence[tuple]) -> None:
        t0 = time.perf_counter()
        self.model.copy_out(pairs)
        self.frames_copied += len(pairs)
        self._spent("copy", "copy_out", t0)

    def copy_pool(self, pairs: Sequence[tuple]) -> None:
        t0 = time.perf_counter()
        self.model.copy_pool(pairs)
        self.frames_copied += len(pairs)
        self._spent("copy", "copy_pool", t0)

    def prefill_pass(self, start: int, end: int, ids) -> None:
        t0 = time.perf_counter()
        self.model.prefill_bench(ids, start, end)
        self._spent("prefill", "prefill", t0)

    def write_tables(self, tables: dict) -> None:
        """``KvStore.tables()``: its "frames" (per decode row the conversation's pool frames) become the device's
        tables. A row that lost its conversation keeps its old table on the device until the next write that binds
        a row: it idles, and an idle row neither reads nor appends."""
        # (with verify blocks the scheduler also gives the frames by ROW of the pass: every row of a block has its
        # conversation's frames; without them a row is a binding slot)
        frames = [list(f) for f in tables.get("frames_by_row", tables["frames"])]
        assert len(frames) == self.rows
        self.tables_written = tables
        if all(not new or new == old for new, old in zip(frames, self._written)):
            self.count["tables_skipped"] += 1
            return
        t0 = time.perf_counter()
        self.model.set_tables(frames)
        self._written = frames
        self._spent("tables", "tables", t0)

    def decode_pass(self, steps: Sequence[tuple]) -> list:
        assert 0 < len(steps) <= self.rows
        if self.clock is not None:
            self.clock.in_decode = True
        t0 = time.perf_counter()
        out = self.model.decode(steps)
        self._spent("decode", "decode", t0)
        self.rows_in_passes += len(steps)
        return out

    # ---- verify blocks (a model built with draft_steps=) -----------------------------------------------------------
    @property
    def max_block(self) -> int:
        return self.model.max_block

    def decode_blocks(self, blocks) -> list:
        """One pass of verify blocks: the model's draft inside the pass (fused/model DecodeModel.decode_blocks)."""
        from models.experimental.hy4_preview.fused.serve.engine import BlockResult

        live = sum(len(b.rows) for b in blocks)
        assert 0 < live <= self.rows
        if self.clock is not None:
            self.clock.in_decode = True
        t0 = time.perf_counter()
        out = [BlockResult(*r) for r in self.model.decode_blocks(blocks)]
        self._spent("decode", "decode", t0)
        self.rows_in_passes += live
        for b, r in zip(blocks, out):  # (the scheduler's statistics: blocks by rows, by (drafts, accepted))
            self.block_rows[len(b.rows)] = self.block_rows.get(len(b.rows), 0) + 1
            key = (len(b.drafts), r.accepted)
            self.accepted[key] = self.accepted.get(key, 0) + 1
        return out

    def pass_cost(self, live_rows: int) -> float:
        """Seconds of a pass with that many rows in use: the measured pass by its live rows (serve/config.py: the
        8-row program's MLP half by live rows, the rest of the loop's pass), what the scheduler weighs a row against."""
        from models.experimental.hy4_preview.fused.serve.config import ServeConfig

        if self._cost is None:
            self._cost = ServeConfig(rows=self.rows, pass_rows=True)
        return self._cost.decode_cost(live_rows)
