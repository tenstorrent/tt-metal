"""Stand-in backend with speculative decoding behind the real plugin and server, no boards: serve/fake_backend.py plus rounds as tt/spec makes them, with the same
tt/spec/loop.py that tt/backend.py uses.

  HY41_BACKEND=models.autoports.tencent_hy4_1_flash.tests.spec_backend:SpecFake   (serve/launch_server.sh --fake sets the plain one: tests/spec_serve.sh)
  HY41_SPEC drafts per round, HY41_SPEC_USERS so many running users by rounds in turns, HY41_FAKE_ROUND_MS, HY41_FAKE_DRAFTS chance that a draft is right

Rejected rows are really written to the pool and the ring, rows beyond the slot's blocks would be, and the raw keys of the unfinished group have four places: an
ordinary step that finds one of them overwritten stops the server, like every other broken rule of the stand-in."""
import os
import random
import time

import numpy as np

from models.autoports.tencent_hy4_1_flash.serve.fake_backend import FakeBackend, chain_of, check
from models.autoports.tencent_hy4_1_flash.tt.spec import loop as L


class SpecFake(FakeBackend):
    def __init__(self, *a):
        super().__init__(*a)
        self.spec = L.Stream(self, self.plan_.slots, self.max_blocks + 1, drafts=int(os.environ.get("HY41_SPEC", 4)), users=int(os.environ.get("HY41_SPEC_USERS", 1)))
        self.keys = np.full((self.plan_.slots, 4, 4), -1, np.int64)
        self.feed, self.lines, self.rng = 0, {}, random.Random(1)
        self.t_round, self.good = float(os.environ.get("HY41_FAKE_ROUND_MS", 12.9)), float(os.environ.get("HY41_FAKE_DRAFTS", 0.75))
        self.tickets = []

    # ---- what loop.py calls. Rounds are carried out at once, their lines are seen when the simulated queue has got there
    def block(self, tokens, pos, slot, sampling, drafts, limit, flow=False):
        self.rows, self.prev, self.slot, self.sampling, self.k, self.limit = [(pos + i, t) for i, t in enumerate(tokens[2:])], tokens[1], slot, sampling, drafts, limit
        # in turns: the slot's last round has written its rejected rows, too
        check(self.next[slot] == pos or flow and pos < self.next[slot] <= pos + drafts, f"slot {slot}: rounds from {pos}, slot holds {self.next[slot]}")

    def raise_limit(self, limit):
        self.limit = limit

    def single(self, last3, pos, slot, sampling):
        check(self.next[slot] == pos, f"slot {slot}: a single row at {pos}, slot holds {self.next[slot]}")
        return self._sample(self._write(slot, pos, np.array([last3[2]], np.int32)), sampling)

    def round(self):
        slot, rows = self.slot, [r for r in self.rows if r[0] < self.limit]
        check(rows, f"slot {slot}: a round without rows at {self.rows[0][0]}, limit {self.limit}")
        res = []
        for pos, tok in rows:
            self.next[slot] = pos  # written again from here on
            res.append(self._sample(self._write(slot, pos, np.array([tok], np.int32)), self.sampling))
        acc = 0
        while acc + 1 < len(rows) and rows[acc + 1][1] == res[acc]:
            acc += 1
        p, a = rows[acc][0] + 1, res[acc]
        line = [rows[acc - 1][1] if acc else self.prev, rows[acc][1], a]
        cell, t = self.pool[self.table[slot, (p - 1) // self.plan_.kv_block], (p - 1) % self.plan_.kv_block].copy(), a
        for i in range(self.k):  # drafts: the stand-in's own next words, with mistakes
            cell["chain"] = chain_of(int(cell["chain"]), np.array([t], np.int32))[-1] if self.rng.random() < self.good else self.rng.getrandbits(63)
            cell["pos"] = p + i
            t = self._sample(cell, self.sampling)
            line.append(t)
        self.rows, self.prev = [(p + i, x) for i, x in enumerate(line[2:])], line[1]
        line += [L.NONE] * (16 - len(line))
        line[8], line[9] = acc, p & 0xFFFF
        self.feed += 1
        self.lines[self.feed] = line, self._queue("round", self.t_round)
        self.lines.pop(self.feed - 64, None)
        return self.feed

    def line(self, feed, timeout_s):
        line, done = self.lines[feed]
        if timeout_s == 0 and time.monotonic() < done:
            return None
        self._wait(done)
        return line

    # ---- the backend, as in tt/backend.py
    def _write(self, slot, start, toks):
        for q in range(max(start, start + len(toks) - 16), start + len(toks)):
            self.keys[slot, q // 4 % 4, q % 4] = q
        return super()._write(slot, start, toks)

    def _ordinary(self):
        """after rounds the plugin's position counts, not the rows that ran ahead"""
        r = self.spec.run
        self.spec.stop()
        for x in self._lanes(r):
            self.next[x.slot], self.resident = x.v, None
            self.sampled.pop(x.slot, None)

    @staticmethod
    def _lanes(r):
        return r.lanes if isinstance(r, L.Turns) else [r] if r else []

    def write_pages(self, slot, first_col, blocks):
        super().write_pages(slot, first_col, blocks)
        self.spec.pages(slot, first_col, blocks)

    def prefill(self, slot, *a):
        self._ordinary()
        self.keys[slot] = -1 if a[1] == 0 else self.keys[slot]
        (self.spec.reading.add if a[3] == "none" else self.spec.reading.discard)(slot)
        return super().prefill(slot, *a)

    def decode(self, step):
        r = self.spec.run
        if r and (step.reload is not None or (step.bucket != 1) != isinstance(r, L.Turns) or step.want != "token"):
            self._ordinary()
        ticket = self.spec.decode(step)
        if ticket:
            self.counts["spec_steps"] += 1
            self.counts["spec_steps_turns"] += step.bucket != 1
            return dict(ticket=ticket, bucket=step.bucket)
        if step.reload is not None:
            for s, p in zip(step.reload.slot_index, step.reload.position):
                for q in range(p // 4 * 4, p) if p >= 0 else ():
                    check(self.keys[s, q // 4 % 4, q % 4] == q, f"slot {s}: ordinary step at {p}, the raw key of {q} is gone (holds {self.keys[s, q // 4 % 4, q % 4]})")
        return super().decode(step)

    def read_begin(self, handle):
        return (handle, []) if "ticket" in handle else super().read_begin(handle)

    def read_end(self, handle):
        if "ticket" not in handle:
            return super().read_end(handle)
        out, t = np.zeros(handle["bucket"], np.int32), self.spec.token(handle["ticket"])
        out[: np.size(t)] = t
        return out

    def snapshot_save(self, slot, pos, snap):
        for x in self._lanes(self.spec.run):
            check(x.slot != slot or pos <= x.v, f"snapshot at {pos}, handed out up to {x.v}")
        super().snapshot_save(slot, pos, snap)

    def snapshot_load(self, *a):
        self._ordinary()
        super().snapshot_load(*a)

    def release(self, slot):
        if any(x.slot == slot for x in self._lanes(self.spec.run)):
            self._ordinary()
        self.spec.reading.discard(slot)
        super().release(slot)

    def stats(self):
        return dict(super().stats(), **self.spec.counts())
