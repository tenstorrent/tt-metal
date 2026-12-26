# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host side of speculative decoding, between the vLLM adapter and the generator's spec_* calls (tt/MODEL_API.md).

A draw depends on (seed, token index) only, so a request has one text, however it is computed. The device's cycles (verify, draw,
accept, draft) produce that text as a stream, a few tokens per cycle and without the host. The host takes tokens from the stream:
a verify step of the plugin is answered with the stream's tokens after its last committed one, as far as its drafts agree with them;
a proposal offers what the stream already knows plus the drafts the running cycle checks. So the answer never depends on when a
cycle was started, and the next cycle starts as soon as the last one's record has arrived, while the plugin still handles it.

The device writes K, V at the positions of all rows of a cycle: a cycle starts only if the blocks for them are allocated, and never on its
own once anything else was submitted after the last one (the blocks may belong to another request by then)."""

from __future__ import annotations

import threading

import numpy as np

WINDOW = 2048  # the drafter attends to this many positions before the anchor


class Coverage:
    """Which positions of every KV block hold the drafter's K, V: one range [lo, hi) per block. Prefill and cycles fill them, the
    plain decode lanes do not."""

    def __init__(self, blocks: int, block: int):
        self.block = block
        self.lo, self.hi = np.zeros(blocks, np.int32), np.zeros(blocks, np.int32)

    def fill(self, blocks, start: int, end: int):
        n = self.block
        for i in range(start // n, -(-end // n)):
            a, b, k = max(start - i * n, 0), min(end - i * n, n), int(blocks[i])
            if not self.lo[k] <= a <= self.hi[k]:
                self.lo[k] = a
            self.hi[k] = b

    def start(self, blocks, anchor: int) -> int:
        """the first position from which all of [start, anchor) is there"""
        at, floor = anchor, max(0, anchor - WINDOW)
        while at > floor:
            i = (at - 1) // self.block
            k, off = int(blocks[i]), at - i * self.block
            if self.hi[k] < off or self.lo[k] >= off:
                break
            at = i * self.block + int(self.lo[k])
            if self.lo[k]:
                break
        return max(at, floor)


class Stream:
    """The text of one request from position `pos` on: tokens[0] sits at `pos`; the last one is the next cycle's anchor."""

    def __init__(self, pos: int, token: int, params: tuple):
        self.pos, self.tokens, self.params = pos, [token], params
        self.drafts: list = []  # the device's drafts after the last token
        self.blocks = None

    @property
    def end(self) -> int:
        return self.pos + len(self.tokens) - 1

    def holds(self, pos: int, token: int) -> bool:
        return self.pos <= pos <= self.end and self.tokens[pos - self.pos] == token

    def after(self, pos: int) -> list:
        return self.tokens[pos - self.pos + 1 :]

    def forget(self, pos: int):
        """the host has committed up to pos"""
        del self.tokens[: pos - self.pos]
        self.pos = pos


class Answer:
    """A verify step's output, computed when it is read."""

    def __init__(self, rows, asked, width):
        self.rows, self.asked, self.width = rows, asked, width  # asked: (row, stream, position, drafts)


class Speculator:
    def __init__(self, gen, num_blocks: int, block: int, width: int, max_seq_len: int, stats):
        self.gen, self.block, self.width, self.max_seq_len, self.stats = gen, block, width, max_seq_len, stats
        self.rows, self.max_users = gen.spec_rows, max(gen.spec_groups)
        self.cover = Coverage(num_blocks, block)
        self.lock = threading.RLock()  # the plugin reads outputs on a thread of its own; every device call goes through here
        self.streams: list[Stream] = []
        self.flight = None  # (handle, streams, rows per group)
        self.resident = False  # the device can go on from its own state
        self.table = np.zeros((self.rows, width), np.int32)

    # ---------------------------------------------------------------- the device
    def disturbed(self):
        """another program used the device: finish the running cycle's bookkeeping later, start no cycle on the old state"""
        self.resident = False

    def _size(self) -> int:
        return self.rows // next(g for g in sorted(self.gen.spec_groups) if g >= len(self.streams))

    def _room(self, streams=None) -> bool:
        """may a cycle write all its rows?"""
        size = self._size()
        for s in streams or self.streams:
            last = s.end + size - 1
            if last >= self.max_seq_len or (s.blocks[s.end // self.block : last // self.block + 1] == 0).any():
                return False
        return True

    def _cycle(self):
        size = self._size()
        if not self.resident:
            tokens, pos = np.zeros(self.rows, np.int32), np.full(self.rows, -1, np.int32)
            leaders, starts = np.arange(self.rows, dtype=np.int32) // size * size, np.zeros(self.rows, np.int32)
            params = [None] * self.rows
            for g, s in enumerate(self.streams):
                r = g * size
                tokens[r], pos[r : r + size] = s.tokens[-1], s.end + np.arange(size)
                starts[r] = self.cover.start(s.blocks, s.end)
                params[r : r + size] = [s.params] * size
            self._table()
            self.gen.spec_start(size, tokens, pos, leaders, starts, self.table, params)
            self.resident = True
            self.stats.add(spec_reloads=1)
        elif self._table():
            self.gen.spec_table(self.table)
        self.flight = (self.gen.spec_cycle(), list(self.streams), size)
        self.stats.add(spec_cycles=1)

    def _table(self) -> bool:
        """the streams' blocks into the table of the group rows -> changed"""
        size, changed = self._size(), False
        for g, s in enumerate(self.streams):
            n = min(self.width, (s.end + 2 * size) // self.block + 1)
            rows = self.table[g * size : (g + 1) * size, :n]
            if (rows != s.blocks[:n]).any():
                rows[:] = s.blocks[:n]
                changed = True
        return changed

    def _resolve(self, go_on: bool):
        """take the running cycle's record; with go_on start the next one at once"""
        handle, streams, size = self.flight
        rec = self.gen.read_finish(handle)
        self.flight = None
        for g, s in enumerate(streams):
            r, n = g * size, int(rec[16 + g * size])
            assert 1 <= n <= size and rec[32 + r] == s.end + n and rec[48 + r] == rec[r + n - 1], (n, s.end, rec.tolist())
            self.cover.fill(s.blocks, s.end, s.end + n)
            s.tokens += [int(t) for t in rec[r : r + n]]
            s.drafts = [int(t) for t in rec[48 + r + 1 : 48 + r + size]]
            self.stats.add(spec_tokens=n, spec_users=1)
        if go_on and self.resident and streams == self.streams and self._room():
            self._cycle()

    # ---------------------------------------------------------------- the plugin's steps
    def begin(self, tokens, positions, tables, params, drafts) -> list | None:
        """Bring the streams in line with the live rows' last committed tokens -> their streams, or None: this step must be decoded
        plainly. All per live row; tables [live, W]: their blocks, 0 where none is allocated."""
        with self.lock:
            if not 0 < len(tokens) <= self.max_users:
                return None
            old, new = self.streams, []
            for i in range(len(tokens)):
                pos, tok, blocks = int(positions[i]), int(tokens[i]), tables[i]
                s = next((s for s in old if s not in new and s.params == params[i] and s.holds(pos, tok)
                          and np.array_equal(s.blocks[: pos // self.block + 1], blocks[: pos // self.block + 1])), None)  # fmt: skip
                if s is None:
                    s = Stream(pos, tok, params[i])
                s.blocks = blocks.copy()
                new.append(s)
            if new != old:
                if self.flight is not None and any(s in new for s in self.flight[1]):
                    self._resolve(False)  # what it found out stays true
                self.streams, self.resident = new, False
            for i, s in enumerate(new):
                s.forget(int(positions[i]))
            if self.flight is None or self.flight[1] != new:
                if self._room():
                    self._cycle()
                elif not all(self._agree(s.after(s.pos), d) < len(s.tokens) - 1 for s, d in zip(new, drafts)):
                    return None  # the end of the context
            return new

    @staticmethod
    def _agree(tokens: list, drafts: list) -> int:
        """how many of the drafts are the text's tokens"""
        return next((j for j, d in enumerate(drafts) if j >= len(tokens) or tokens[j] != d), len(drafts))

    def answer(self, a: Answer) -> np.ndarray:
        """[rows, width]: the stream's tokens after each row's last committed one, up to the first draft that differs from them"""
        out = np.zeros((a.rows, a.width), np.int32)
        with self.lock:
            for row, s, pos, drafts in a.asked:
                while True:
                    t = s.after(pos)
                    same = self._agree(t, drafts)
                    if same < len(t):
                        break
                    if self.flight is None or s not in self.flight[1]:
                        assert self._room(), "a proposal no cycle can check"
                        self._cycle()
                    self._resolve(True)
                out[row, : same + 1] = t[: same + 1]
        self.stats.add(spec_steps=1)
        return out

    def offer(self, pos: int, token: int, k: int) -> list:
        """drafts after the token the host has just committed at pos"""
        with self.lock:
            s = next((s for s in self.streams if s.holds(pos, token)), None)
            if s is None:
                return []
            known = s.after(pos)
            if (self.flight is not None and s in self.flight[1]) or (s.drafts and self._room()):
                return (known + s.drafts)[:k]
            return known[:-1][:k]
