# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host side of speculative decoding, between the vLLM adapter and the generator's spec_* calls (tt/MODEL_API.md).

A draw depends on (seed, token index) only, so a request has one text, however it is computed. The device's cycles (verify, draw,
accept, draft) produce that text as a stream, a few tokens per cycle and without the host. The host takes tokens from the stream:
a verify step of the plugin is answered with the stream's tokens after its last committed one, as far as its drafts agree with them;
a proposal offers what the stream already knows plus the drafts the running cycle checks. So the answer never depends on when a
cycle was started, and the next cycle starts as soon as the last one's record has arrived, while the plugin still handles it.

The device writes K, V at the positions of all rows of a cycle: a cycle starts only if the blocks for them are allocated, and never on its
own once anything else was submitted after the last one (the blocks may belong to another request by then).

A cycle has 16 rows or, where the generator has those lanes, 8 (shorter, with fewer drafts) or 32 (for more requests). The device's state is only the KV cache, so any
cycle may be the other lane's. Widths chooses by the tokens the last cycles committed."""

from __future__ import annotations

import threading

import numpy as np

WINDOW = 2048  # the drafter attends to this many positions before the anchor
EOS = frozenset((200001, 200008))  # generation_config.json: these end a reply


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


class Widths:
    """Which lane commits more tokens per ms. For a stream whose last cycles committed n tokens each, a narrower cycle would have committed
    min(n, its size); a wider one more only where n reached the size: then `tail` more on average, learned from the wide cycles."""

    KEEP, GAIN, FADE = 12, 1.04, 1 / 24  # cycles between two changes; what a change must promise; weight of the newest cycle

    def __init__(self, lanes: dict):
        self.lanes = lanes  # rows -> request groups -> ms per cycle: [(position, ms), ...]
        self.since, self.tail = 0, {}

    def fits(self, rows: int, users: int) -> bool:
        return users <= max(self.lanes[rows])

    def groups(self, rows: int, users: int) -> int:
        return min(g for g in self.lanes[rows] if g >= users)

    def size(self, rows: int, users: int) -> int:
        return rows // self.groups(rows, users)

    def ms(self, rows: int, users: int, position: int) -> float:
        at = self.lanes[rows][self.groups(rows, users)]
        return float(np.interp(position, [p for p, _ in at], [t for _, t in at]))

    def saw(self, stream, n: int, size: int):
        f = self.FADE
        for k in stream.mean:  # what a cycle of k tokens would have committed
            x = min(n, k)
            if n == size < k:
                x += self.tail.get((size, k), (k - size) / 2)
            elif size == k:
                for j in stream.mean:
                    if j < k and n >= j:
                        self.tail[j, k] = (1 - f) * self.tail.get((j, k), (k - j) / 2) + f * (n - j)
            stream.mean[k] += f * (x - stream.mean[k])
        self.since += 1

    def best(self, rows: int, streams: list) -> int:
        """the lane for the next cycle; `rows`: the one running, 0: none"""
        users, able = len(streams), [r for r in self.lanes if self.fits(r, len(streams))]
        rate = lambda r: sum(s.mean[self.size(r, users)] for s in streams) / self.ms(r, users, max(s.end for s in streams))  # noqa: E731
        if rows not in able:
            return max(able, key=rate)
        if self.since < self.KEEP:
            return rows
        r = max(able, key=rate)
        return r if rate(r) > self.GAIN * rate(rows) else rows


class Stream:
    """The text of one request from position `pos` on: tokens[0] sits at `pos`; the last one is the next cycle's anchor."""

    def __init__(self, pos: int, token: int, params: tuple):
        self.pos, self.tokens, self.params = pos, [token], params
        self.drafts: list = []  # the device's drafts after the last token
        self.mean = {2: 1.9, 4: 2.9, 8: 3.9, 16: 4.5}  # tokens a cycle of so many rows commits, lately
        self.blocks, self.last = None, None  # last: the position of the last token the request may have, once the host has said so
        self.given: dict = {}  # position of the last token an answer gave -> the batch row it was for
        self.over = False  # a prefill has written into its blocks: its request is gone, or starts anew

    @property
    def end(self) -> int:
        return self.pos + len(self.tokens) - 1

    def holds(self, pos: int, token: int) -> bool:
        return self.pos <= pos <= self.end and self.tokens[pos - self.pos] == token

    def past(self, pos: int) -> bool:
        """is pos behind everything the request may have? A step submitted before the host had the last token can stand there"""
        return self.last is not None and pos > self.end >= self.last

    def after(self, pos: int) -> list:
        return self.tokens[pos - self.pos + 1 :]

    def ended(self) -> bool:
        """nothing after `end` can be wanted: the text ends there or before"""
        return (self.last is not None and self.end >= self.last) or not EOS.isdisjoint(self.after(self.pos))

    def forget(self, pos: int):
        """the host has committed up to pos"""
        pos = min(pos, self.end)
        del self.tokens[: pos - self.pos]
        self.pos = pos
        self.given = {p: r for p, r in self.given.items() if p >= pos}


class Answer:
    """A verify step's output, computed when it is read."""

    def __init__(self, rows, asked, width):
        self.rows, self.asked, self.width = rows, asked, width  # asked: (row, stream, position, drafts)


class Speculator:
    def __init__(self, gen, num_blocks: int, block: int, width: int, max_seq_len: int, stats):
        self.gen, self.block, self.width, self.max_seq_len, self.stats = gen, block, width, max_seq_len, stats
        self.widths = Widths(gen.spec_lanes)
        self.rows, self.max_users = 0, max(map(max, gen.spec_lanes.values()))
        self.cover = Coverage(num_blocks, block)
        self.lock = threading.RLock()  # the plugin reads outputs on a thread of its own; every device call goes through here
        self.streams: list[Stream] = []
        self.flight = None  # (handle, streams, rows per group)
        self.told = True  # the streams' `last` belong to the requests of now: not after a prefill, whose request may go on in a stream it finds
        self.resident = False  # the device can go on from its own state
        self.table = np.zeros((max(gen.spec_lanes), width), np.int32)  # its first `rows` rows are the running lane's

    # ---------------------------------------------------------------- the device
    def disturbed(self):
        """another program used the device: finish the running cycle's bookkeeping later, start no cycle on the old state"""
        self.resident, self.told = False, False

    def prefilled(self, rows):
        """prompts have been written, all of the call's: note where the drafter's K, V are, and end the streams that had those blocks. A new
        request may have the blocks, seed, length and first token of a dead one, and another text."""
        if self.flight is not None:
            self._resolve(False)  # it ran before the prompts, so what it notes about its blocks comes before what they note
        written = set()
        for r in rows:
            self.cover.fill(r.blocks, r.start, r.end)
            written.update(int(b) for b in r.blocks[r.start // self.block :])
        for s in self.streams:
            s.over |= not written.isdisjoint(s.blocks[: s.end // self.block + 1].tolist())

    def _size(self) -> int:
        return self.widths.size(self.rows, len(self.streams))

    def _room(self, rows=None) -> bool:
        """may a cycle (of the lane with `rows`) write all its rows?"""
        size = self.widths.size(rows or self.rows, len(self.streams))
        for s in self.streams:
            last = s.end + size - 1
            if last >= self.max_seq_len or (s.blocks[s.end // self.block : last // self.block + 1] == 0).any():
                return False
        return True

    def _cycle(self):
        assert not any(s.over for s in self.streams), "a cycle for a request whose blocks another one has"
        rows = self.widths.best(self.rows, self.streams)
        if rows != self.rows and self._room(rows=rows):
            self.stats.add(spec_switches=1)
            self.rows, self.resident, self.widths.since = rows, False, 0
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
            self.table[:] = 0  # no block of a longer request that had these rows before
            self._table()
            self.gen.spec_start(size, tokens, pos, leaders, starts, self.table[: self.rows], params)
            self.resident = True
            self.stats.add(spec_reloads=1)
        elif self._table():
            self.gen.spec_table(self.table[: self.rows])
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
        p = len(rec) // 4  # places of a field (tt/spec.py)
        self.flight = None
        for g, s in enumerate(streams):
            r, n = g * size, int(rec[p + g * size])
            assert 1 <= n <= size and rec[2 * p + r] == s.end + n and rec[3 * p + r] == rec[r + n - 1], (n, s.end, rec.tolist())
            self.cover.fill(s.blocks, s.end, s.end + n)
            s.tokens += [int(t) for t in rec[r : r + n]]
            s.drafts = [int(t) for t in rec[3 * p + r + 1 : 3 * p + r + size]]
            self.widths.saw(s, n, size)
            self.stats.add(spec_tokens=n, spec_users=1, **({"spec_narrow": 1} if self.rows < 16 else {}))
        # where every reply has ended, another cycle would only stand before the next request's prefill
        if go_on and not all(s.ended() for s in streams) and self.resident and streams == self.streams and self._room():
            self._cycle()

    def _one_token(self, s):
        """The stream's next token by a plain step. A block of drafts older than the last cycle can take several cycles to check, and near the
        end of the context (or of the blocks a request has) the last of them may have no room for its rows."""
        assert not s.over, "a token for a request whose blocks another one has"
        self.resident = False
        s.tokens.append(self.gen.one_token(s.tokens[-1], s.end, s.blocks, s.params))
        s.drafts = []
        self.stats.add(spec_single_tokens=1)

    # ---------------------------------------------------------------- the plugin's steps
    def begin(self, tokens, positions, tables, params, drafts) -> list | None:
        """Bring the streams in line with the live rows' last committed tokens -> their streams, or None: this step must be decoded
        plainly. All per live row; tables [live, W]: their blocks, 0 where none is allocated."""
        with self.lock:
            if not 0 < len(tokens) <= self.max_users:
                return None
            old, new = self.streams, []
            if not self.told:
                for s in old:
                    s.last = None
                self.told = True
            for i in range(len(tokens)):
                pos, tok, blocks = int(positions[i]), int(tokens[i]), tables[i]
                n = [min(pos, s.end) // self.block + 1 for s in old]
                s = next((s for s, n in zip(old, n) if s not in new and not s.over and s.params == params[i] and (s.holds(pos, tok) or s.past(pos))
                          and np.array_equal(s.blocks[:n], blocks[:n])), None)  # fmt: skip
                if s is None:
                    s = Stream(pos, tok, params[i])
                s.blocks = blocks.copy()
                new.append(s)
            if new != old:
                if self.flight is not None and any(s in new for s in self.flight[1]):
                    self._resolve(False)  # what it found out stays true
                self.streams, self.resident = new, False
                if len(new) != len(old):
                    self.rows, self.widths.since = self.widths.best(0, new), 0
            for i, s in enumerate(new):
                s.forget(int(positions[i]))
            if (self.flight is None or self.flight[1] != new) and not all(s.ended() for s in new):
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
                    if s.last is not None and s.end >= s.last:
                        t = t + [0]  # past max_tokens: the host drops it, so no cycle for it (this step was submitted before the last token was known)
                        break
                    if self.flight is None or s not in self.flight[1]:
                        if not self._room():
                            self._one_token(s)
                            continue
                        self._cycle()
                    self._resolve(True)
                out[row, : same + 1] = t[: same + 1]
                s.given[pos + same + 1] = row
        self.stats.add(spec_steps=1)
        return out

    def offer(self, row: int, pos: int, token: int, k: int, last=None) -> list:
        """drafts after the token the host has just committed at pos in `row` of the batch. By row: two requests may stand at the same
        position with the same token, and one must not get the other's `last`."""
        with self.lock:
            s = next((s for s in self.streams if s.given.get(pos) == row and s.holds(pos, token)), None)
            if s is None:
                return []
            if last is not None and last >= 0:
                s.last = last
            known = s.after(pos)
            if (self.flight is not None and s in self.flight[1]) or (s.drafts and self._room()):
                return (known + s.drafts)[:k]
            return known[:-1][:k]
