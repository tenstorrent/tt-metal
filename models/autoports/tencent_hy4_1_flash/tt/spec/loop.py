"""Speculative decoding for one running user behind a backend that is asked for one token per step (SPECULATIVE.md, "Serving: vLLM is not told").

start() sets position and history, every step() hands out a ticket for the next token, token(ticket) gives it, also after stop() and a later start(): a step that was
submitted before a request ended is read when the next one may be running. In between rounds run on the device: a verify
pass and the drafter, which prepares the next round itself; two under way at most. Each round publishes one line (tt/kernels/s.hpp L_ACC): the two tokens
before the anchor, the anchor, the drafts, how many rows of its pass were right, the anchor's position.

The device behind it (`dev`): tt/spec/program.py Verify, or the stand-in of tests/test_spec_loop.py. It has
  block(last3, pos, slot, sampling, drafts=, limit=)   the next round starts from the host's token at pos
  round() -> feed                                      submits one round
  raise_limit(limit)                                   rows below this position may be written from the next submitted round on
  single(last3, pos, slot, sampling) -> token          one row of the pass without the drafter, waited for
  line(feed, timeout_s) -> 16 ids                      the published line; timeout_s 0: None if it is not there yet"""
import threading
import time

import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY

DRAFTS, NONE, BLOCK, AHEAD = 4, 0x1FFFF, 256, 2
# The drafter lays out 4 rows from the new anchor on, however many drafts are asked for, and its kernels look up the pages of all of them (s_d_a.hpp). The page
# table has 4096 columns; one more read would land on weights in L1. So rounds have no row from here on, and the last tokens of a full context are single rows
END = 4096 * BLOCK - 4


class Clock:
    """from one round's line to the next one's as the host sees them, for rounds that were under way already; the longest of them with what they were made of:
    wait: a thread stood waiting for the line (the round, the engram's rows, or that thread not running); else: nobody did, the caller was busy elsewhere;
    given: when the round was submitted, before the line of the one before (< 0) or behind it"""

    KEEP, FROM = 5, 0.05  # so many, from so many s on

    def __init__(self, before=lambda: None):
        self.before, self.last, self.timed, self.took, self.longest, self.waited, self.slow = before, None, 0, 0.0, 0.0, 0.0, []

    def line(self, feed, given, asked, more):
        """the line of round `feed`, submitted at `given`, has been read by a thread that has stood waiting for it since `asked`; more: another round is under way"""
        now = time.perf_counter()
        if self.last is not None:
            took = now - self.last
            wait = min(now - asked, took)
            self.timed, self.took, self.longest, self.waited = self.timed + 1, self.took + took, max(self.longest, took), max(self.waited, wait)
            if took >= self.FROM:
                ms = lambda x: round(1e3 * x, 1)
                self.slow = longest(self.slow + [{"ms": ms(took), "wait": ms(wait), "else": ms(took - wait), "given": ms(given - self.last), "round": feed, "at": time.strftime("%H:%M:%S"), "before": self.before()}])
        self.last = now if more else None


def longest(slow):
    return sorted(slow, key=lambda x: -x["ms"])[: Clock.KEEP]


class Run:
    """from one start() to its stop()"""

    def __init__(self, dev, k, last3, pos, slot, sampling, blocks, log, end=END, before=lambda: None):
        self.log = log  # called with (feed, anchor known then, rounds under way before it) for every round
        self.dev, self.k, self.slot, self.lock = dev, k, slot, threading.Lock()
        self.v = self.anchor = pos  # v: the position that the plugin's next step consumes
        self.end, self.sampling = end, sampling
        self.limit = min(BLOCK * blocks, end)
        self.tok = {pos - 2 + i: int(t) for i, t in enumerate(last3)}  # the last two before the anchor stay: single() needs them
        self.drafted, self.way, self.first = [], [], True  # first: the round behind block() has one row
        self.rounds = self.given = 0  # for the statistics: rounds read, tokens they brought
        self.clock = Clock(before)
        dev.block([int(t) for t in last3], pos, slot, sampling, drafts=k, limit=self.limit)
        self.submit()

    def step(self):
        """the plugin's thread. Only here rounds are submitted, so that no other thread calls into ttnn"""
        with self.lock:
            self.v += 1
        while self.way and self.read(0.0):
            pass
        self.submit()
        while self.v > self.anchor + len(self.way):  # each round brings one token at least: what is handed out will come
            if not self.way and self.anchor >= self.end:
                self.single()
                continue
            self.read(10.0)
            self.submit()
        return self.v

    def single(self):
        a = self.anchor
        t = self.dev.single([self.tok[a - 2], self.tok[a - 1], self.tok[a]], a, self.slot, self.sampling)
        with self.lock:
            self.tok[a + 1], self.anchor = t, a + 1

    def token(self, n, timeout_s):
        """the thread that reads results; may be another one"""
        while n > self.anchor:
            if not self.read(timeout_s) and n > self.anchor:
                raise RuntimeError(f"token {n} was never asked for: v {self.v}, anchor {self.anchor}")
        with self.lock:
            for q in [q for q in self.tok if q < n - 2]:
                del self.tok[q]
            return self.tok[n]

    def submit(self):
        """rules: SPECULATIVE.md. The anchor of the round submitted next is `top` at most: each one under way moves it by drafts + 1 at most"""
        with self.lock:
            while len(self.way) < AHEAD:
                top = self.anchor + (self.k + 1) * len(self.way)
                pages = top < self.limit  # the device drops drafts beyond, but a round needs its anchor
                keys = top + self.k <= 4 * (self.v // 4) + 15  # raw keys of the group that an ordinary step at v would go on in
                if not (pages and keys):
                    if not self.way and self.v > self.anchor and self.anchor < self.end:
                        raise RuntimeError(f"no round may run: v {self.v}, anchor {self.anchor}, limit {self.limit}")
                    return
                feed = self.dev.round()
                self.log(feed, self.anchor, len(self.way))
                self.way.append((feed, time.perf_counter()))

    def read(self, timeout_s):
        """the oldest round's line; the lock is not held while it is waited for. False: not there yet"""
        with self.lock:
            if not self.way:
                return False
            feed, given = self.way[0]
        asked = time.perf_counter()
        t = self.dev.line(feed, timeout_s)
        if t is None:
            return False
        with self.lock:
            if not self.way or self.way[0][0] != feed:
                return True  # the other thread has taken it
            self.clock.line(feed, given, asked, len(self.way) > 1)
            acc, pos = int(t[8]), int(t[9])
            p = self.anchor + acc + 1
            if acc > (0 if self.first else len(self.drafted)) or p & 0xFFFF != pos or (acc and int(t[1]) != self.drafted[acc - 1]):
                raise RuntimeError(f"line of a round does not follow the one before: anchor {self.anchor}, drafts {self.drafted}, line {[int(x) for x in t[:10]]}")
            for i in range(acc):
                self.tok[self.anchor + 1 + i] = self.drafted[i]
            self.tok[p] = int(t[2])
            self.rounds, self.given = self.rounds + 1, self.given + acc + 1
            self.drafted, self.first = [int(x) for x in t[3 : 3 + self.k] if x != NONE], False
            self.way.pop(0)
            self.anchor = p
        return True


class Stream:
    """what a backend calls (tt/backend.py; tests/spec_backend.py for the stand-in)"""

    def __init__(self, dev, slots, columns, drafts=DRAFTS, log=lambda *a: None, end=END, users=1, before=lambda: None):
        """columns: width of a slot's page table. users: up to so many rows by rounds in turns (turns.py). before: what ran last, asked for behind a slow round"""
        self.dev, self.k, self.run, self.log, self.end, self.users = dev, drafts, None, log, end, users
        self.reading = set()  # slots whose prompt has been read in part: more of it comes between a few steps, too few for turns to pay
        self.table = np.zeros((slots, columns), np.int32)
        self.stats = dict.fromkeys(("spec_starts", "spec_starts_turns", "spec_starts_kept", "spec_rounds_read", "spec_tokens_read", "spec_tokens_given", "spec_tokens_dropped", "spec_rounds_unread", "spec_rounds_timed", "spec_rounds_s"), 0)
        self.before, self.longest, self.waited, self.slow = before, 0.0, 0.0, []

    def pages(self, slot, first_col, blocks):
        """write_pages: a round writes ahead of the plugin, so it needs to know where the slot's blocks end. The adapter writes a request's whole
        row, zeros (the null block) behind its blocks included, wherever it differs from the row before (generator_vllm.py _write_pages)"""
        self.table[slot, first_col : first_col + len(blocks)] = blocks
        r = self.run
        if isinstance(r, Turns):
            if x := r.lane(slot):
                r.limit(x, min(BLOCK * self.columns(slot), self.end))
        elif r and r.slot == slot:
            limit = min(BLOCK * self.columns(slot), self.end)
            if limit != r.limit:
                r.limit = limit
                self.dev.raise_limit(limit)

    def columns(self, slot):
        free = np.flatnonzero(self.table[slot] == 0)
        return int(free[0]) if len(free) else self.table.shape[1]

    def decode(self, step):
        """-> a ticket, or None if the step is to go the ordinary way; then no stream runs any more"""
        r = step.reload
        if self.users > 1 and step.bucket > 1:
            return self.several(step)
        if step.bucket != 1 or step.want != "token" or (r is None and self.run is None) or (r is not None and r.position[0] < 0):
            self.stop()
            return None
        if r is not None:
            self.start([int(t) for t in r.last3[0]], int(r.position[0]), int(r.slot_index[0]), r.sampling[0])
        return self.step()

    def several(self, step):
        r, rows = step.reload, 0
        if step.want == "token" and r is None and isinstance(self.run, Turns):
            return self.step()
        if step.want == "token" and r is not None:
            rows = int((np.asarray(r.position) >= 0).sum())
            if self.reading and rows <= self.users:
                self.stats["spec_starts_kept"] += rows > 1
                rows = 0
        if not 1 < rows <= self.users:
            self.stop()
            return None
        self.stop()
        self.stats["spec_starts"] += 1
        self.stats["spec_starts_turns"] += 1
        self.run = Turns(self.dev, self.k, [([int(t) for t in r.last3[i]], int(r.position[i]), int(r.slot_index[i]), r.sampling[i], self.columns(int(r.slot_index[i]))) for i in range(rows)], self.log, self.end, self.before)
        return self.step()

    def start(self, last3, pos, slot, sampling=GREEDY):
        """last3[2] is consumed at pos"""
        self.stop()
        self.stats["spec_starts"] += 1
        self.run = Run(self.dev, self.k, last3, pos, slot, sampling, self.columns(slot), self.log, self.end, self.before)

    def step(self):
        """one token more is wanted: -> its ticket"""
        self.stats["spec_tokens_given"] += len(self.run.lanes) if isinstance(self.run, Turns) else 1
        return self.run, self.run.step()

    def token(self, ticket, timeout_s=10.0):
        """tickets of a run are asked for in order. Of a run in turns: the rows' tokens"""
        if isinstance(ticket[0], Turns):
            return [ticket[0].token(i, n, timeout_s) for i, n in enumerate(ticket[1])]
        return ticket[0].token(ticket[1], timeout_s)

    def stop(self):
        """drops what has not been handed out. What is under way still runs and writes only behind the last token handed out; the next program
        waits for it (Arena.load) and starts from a reload"""
        r, self.run = self.run, None
        if r:
            with r.lock:
                for k, n in self._read(r).items():
                    self.stats[k] += n
                self.longest, self.waited, self.slow = self._slow(r)
                self.stats["spec_tokens_dropped"] += sum(max(0, x.anchor - x.v) for x in (r.lanes if isinstance(r, Turns) else [r]))
                self.stats["spec_rounds_unread"] += len(r.way)

    def release(self, slot):
        self.reading.discard(slot)
        r = self.run
        if r and (r.lane(slot) if isinstance(r, Turns) else r.slot == slot):
            self.stop()

    @staticmethod
    def _read(r):
        return dict(spec_rounds_read=r.rounds, spec_tokens_read=r.given, spec_rounds_timed=r.clock.timed, spec_rounds_s=r.clock.took)

    def _slow(self, r):
        """the longest round, the longest wait for a line, and Clock's slow rounds, with those of run r"""
        c = r.clock if r else Clock()
        return max(self.longest, c.longest), max(self.waited, c.waited), longest(self.slow + c.slow)

    def counts(self):
        """acceptance: spec_tokens_read / spec_rounds_read tokens a round. Waste: dropped tokens, and rounds nobody waited for.
        Times: from one round's line to the next one's as the host sees them, for rounds that were under way already: late reads of the host are in it
        (spec_round_ms_longest; without them: spec_round_ms_waited; spec_slow: what the longest were made of, see Clock)"""
        run = self.run
        now = self._read(run) if run else {}
        out = {k: n + now.get(k, 0) for k, n in self.stats.items()}
        s, (longest_, waited, slow) = out.pop("spec_rounds_s"), self._slow(run)
        if self.users == 1:
            del out["spec_starts_turns"], out["spec_starts_kept"]
        return dict(out, spec_round_ms_mean=round(1e3 * s / max(1, out["spec_rounds_timed"]), 3), spec_round_ms_longest=round(1e3 * longest_, 3), spec_round_ms_waited=round(1e3 * waited, 3), spec_slow=slow)


from models.autoports.tencent_hy4_1_flash.tt.spec.turns import Turns  # noqa: E402  (it uses this module's constants)
