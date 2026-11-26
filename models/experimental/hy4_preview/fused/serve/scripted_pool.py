# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A stand-in for ``fused/model/prefill_decode_model.py`` ``PrefillDecodeModel(pool_frames=)`` (the workbench + pool
form) that holds no device: for proofs of ``generator_vllm_engine.py`` under the real vLLM and plugin.

Every frame of the pool and of the workbench holds the TOKEN that was written at each of its positions (-1: never
written), by the same six operations as the device model's: ``copy_in`` / ``copy_out`` / ``copy_pool`` copy whole
frames, ``prefill_bench`` writes a pass's tokens into the workbench, ``decode`` appends each live row's token to the
frame its table maps the position to. A row's next token is a pure function of the tokens its table's frames hold
below its position plus the token it runs (``pool_token``), so what a request must receive can be computed from its
prompt alone (``expected``), and any bookkeeping error of the caller (a frame of another conversation in a table, a
workbench that does not hold the prefix, a frame read before it was copied out, a table not written again after a
frame was added) changes the tokens or trips one of the checks here, which are the device model's contract:

    prefill_bench    start on the grid, at most a chunk, and the workbench holds exactly ids[:start] below start
    set_tables       a frame is in one row's table only, unless the rows carry the same list
    decode           a row at most once; its frames cover the position; every position below it was written
"""

from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace

import numpy as np

FRAME = 8192
LOW, SPAN = 1000, 99000  # outputs are ordinary text tokens: ids in [LOW, LOW + SPAN)


def pool_token(history) -> int:
    """The next token after ``history`` (every token of the conversation so far, the one just run included)."""
    digest = hashlib.blake2b(np.asarray(history, dtype=np.int32).tobytes(), digest_size=8).digest()
    return LOW + int.from_bytes(digest, "big") % SPAN


def expected(prompt, count: int) -> list:
    """The ``count`` tokens a greedy request with this prompt must receive."""
    history, out = [int(t) for t in prompt], []
    for _ in range(count):
        out.append(pool_token(history))
        history.append(out[-1])
    return out


class ScriptedPoolModel:
    rows = 8
    prefill_chunk = 4096
    prefill_grid = 4096
    pooled = True
    _opened = False  # (as a device model built on a mesh someone else opened)

    def __init__(self, mesh_device=None, max_positions=65536, pool_frames=64, vocab=120832, pass_s=0.0, prefill_s=0.0, keep_logits=False, **ignored):  # fmt: skip
        self.mesh = mesh_device
        self.max_positions = -(-int(max_positions) // FRAME) * FRAME
        self.bench_frames = self.max_positions // FRAME
        self.pool_frames = int(pool_frames)
        self.vocab = int(vocab)
        self.pass_s, self.prefill_s = float(pass_s), float(prefill_s)
        self.pool = [np.full(FRAME, -1, dtype=np.int32) for _ in range(self.pool_frames)]
        self.bench = [np.full(FRAME, -1, dtype=np.int32) for _ in range(self.bench_frames)]
        self.tables = [[] for _ in range(self.rows)]
        self.dm = SimpleNamespace(supports_logits=bool(keep_logits))
        self.calls = {"copy_in": 0, "copy_out": 0, "copy_pool": 0, "prefill": 0, "tables": 0, "decode": 0}
        self.closed = 0
        self.ignored = dict(ignored)

    @classmethod
    def on_mesh(cls, mesh_device, **kw):
        return cls(mesh_device=mesh_device, **kw)

    # ---- the three copies ------------------------------------------------------------------------------------------
    def copy_in(self, pairs) -> None:
        self.calls["copy_in"] += 1
        for pool, bench in pairs:
            self.bench[int(bench)] = self.pool[int(pool)].copy()

    def copy_out(self, pairs) -> None:
        self.calls["copy_out"] += 1
        for bench, pool in pairs:
            self.pool[int(pool)] = self.bench[int(bench)].copy()

    def copy_pool(self, pairs) -> None:
        self.calls["copy_pool"] += 1
        sources = [self.pool[int(a)].copy() for a, _ in pairs]
        for (_, b), frame in zip(pairs, sources):
            self.pool[int(b)] = frame

    # ---- prefill ---------------------------------------------------------------------------------------------------
    def prefill_bench(self, ids, start: int, end: int) -> None:
        start, end = int(start), int(end)
        assert start % self.prefill_grid == 0 and 0 < end - start <= self.prefill_chunk, (start, end)
        assert end <= len(ids) and end <= self.bench_frames * FRAME, (end, len(ids), self.bench_frames)
        ids = np.asarray(ids[:end], dtype=np.int32)
        for j in range(-(-start // FRAME)):
            lo, hi = j * FRAME, min((j + 1) * FRAME, start)
            assert (
                self.bench[j][: hi - lo] == ids[lo:hi]
            ).all(), f"the workbench does not hold ids[{lo}:{hi}] of the conversation a pass from {start} continues"
        for position in range(start, end):
            self.bench[position // FRAME][position % FRAME] = ids[position]
        self.calls["prefill"] += 1
        if self.prefill_s:
            time.sleep(self.prefill_s)

    # ---- decode ----------------------------------------------------------------------------------------------------
    def set_tables(self, frames) -> None:
        assert len(frames) == self.rows, len(frames)
        ids = [[int(f) for f in (row or [])] for row in frames]
        owner = {}
        for row in ids:
            for f in row:
                assert owner.setdefault(f, row) == row, "a frame is in the tables of two rows of different conversations"
            assert len(set(row)) == len(row), "a frame twice in a row's table"
            assert all(0 <= f < self.pool_frames for f in row), (row, self.pool_frames)
            assert len(row) <= self.bench_frames, (len(row), self.bench_frames)
        self.tables = ids
        self.calls["tables"] += 1

    def decode(self, steps, want_logits: bool = False):
        import torch

        seen, out = set(), []
        logits = torch.zeros(self.rows, self.vocab) if want_logits else None
        assert steps, "a pass without a live row"
        for row, token, position in steps:
            row, token, position = int(row), int(token), int(position)
            assert row not in seen, f"row {row} twice in one pass"
            seen.add(row)
            table = self.tables[row]
            assert 0 <= position < self.max_positions and position // FRAME < len(table), (
                f"row {row}: position {position}, its table maps {len(table)} frames"
            )
            history = np.concatenate([self.pool[f] for f in table[: position // FRAME + 1]])[:position]
            assert (history >= 0).all(), (
                f"row {row}: position {int(np.argmax(history < 0))} below {position} was never written on frames {table}"
            )
            self.pool[table[position // FRAME]][position % FRAME] = token
            nxt = pool_token(np.append(history, np.int32(token)))
            out.append(nxt)
            if want_logits:
                logits[row, nxt] = 10.0
                logits[row, LOW + (nxt - LOW + 1) % SPAN] = 9.0
        self.calls["decode"] += 1
        if self.pass_s:
            time.sleep(self.pass_s)
        return (out, logits) if want_logits else out

    def close(self) -> None:
        assert self.closed == 0, "closed twice"
        self.closed += 1
