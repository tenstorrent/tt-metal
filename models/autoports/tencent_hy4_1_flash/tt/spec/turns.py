"""Two (or three) running users by speculative rounds: whole rounds in turns (SPECULATIVE.md, "Two users in turns").

A round of one slot leaves nothing on the device that its next one needs but the header, and the host has that from the published line: the anchor, its drafts, the
position. So the next round of a slot can start from the host's rows (dev.block) after any number of rounds of other slots, with all its drafts. As with one user two
rounds at most are under way; a slot's round is submitted when the line of its last one has been read, or right behind that one, where the device goes on by itself.
A step of the plugin takes one token of every row, so the next round belongs to the slot with the fewest tokens in hand.

The rules about pages, raw keys and the table's end are those of loop.py, for each slot with its own v, anchor and limit. dev is loop.py's, and
  block(tokens, pos, slot, sampling, drafts=, limit=, flow=True)   tokens: the two before the anchor, the anchor, its drafts; flow: rounds may be under way, nothing is waited for"""
import threading
import time

from models.autoports.tencent_hy4_1_flash.tt.spec import loop as L


class Lane:
    """one slot of a run"""

    def __init__(self, k, last3, pos, slot, sampling, blocks, end):
        self.k, self.slot, self.sampling, self.end = k, slot, sampling, end
        self.v = self.anchor = pos
        self.limit = min(L.BLOCK * blocks, end)
        self.tok, self.drafted, self.way = {pos - 2 + i: int(t) for i, t in enumerate(last3)}, [], 0  # way: its rounds under way

    def may(self):
        """a round of this slot behind those under way: is its anchor on the slot's pages, and do the raw keys stay that an ordinary step at v needs?"""
        top = self.anchor + (self.k + 1) * self.way
        return top < self.limit and top + self.k <= 4 * (self.v // 4) + 15


class Turns:
    """from one start of several rows to its stop; row i of the plugin's batch is lane i"""

    def __init__(self, dev, k, rows, log, end=L.END):
        """rows: [(last3, pos, slot, sampling, blocks)]"""
        assert len({r[2] for r in rows}) == len(rows) > 1
        self.dev, self.k, self.log, self.lock = dev, k, log, threading.Lock()
        self.lanes = [Lane(k, *r, end) for r in rows]
        self.way, self.at = [], None  # way: (feed, lane), oldest first; at: the lane whose header the device holds, None: nobody's
        self.rounds = self.given = 0
        self.last, self.timed, self.took, self.longest = None, 0, 0.0, 0.0
        self.submit()

    def lane(self, slot):
        return next((x for x in self.lanes if x.slot == slot), None)

    def step(self):
        """the plugin's thread. Only here rounds are submitted -> the position of every row's next token"""
        with self.lock:
            for x in self.lanes:
                x.v += 1
        while self.way and self.read(0.0):
            pass
        self.submit()
        while short := [x for x in self.lanes if x.v > x.anchor + x.way]:  # each round brings one token at least
            tail = [x for x in short if not x.way and x.anchor >= x.end]
            if tail:
                self.single(tail[0])
            else:
                self.read(10.0)
            self.submit()
        return [x.v for x in self.lanes]

    def single(self, x):
        """the last tokens of a full context, see loop.END"""
        a = x.anchor
        t = self.dev.single([x.tok[a - 2], x.tok[a - 1], x.tok[a]], a, x.slot, x.sampling)
        with self.lock:
            x.tok[a + 1], x.anchor, x.drafted, self.at = t, a + 1, [], None

    def token(self, i, n, timeout_s):
        """row i's token n; the thread that reads results, maybe another one"""
        x = self.lanes[i]
        while n > x.anchor:
            if not self.read(timeout_s) and n > x.anchor:
                raise RuntimeError(f"slot {x.slot}: token {n} was never asked for: v {x.v}, anchor {x.anchor}")
        with self.lock:
            for q in [q for q in x.tok if q < n - 2]:
                del x.tok[q]
            return x.tok[n]

    def pick(self):
        """the lane of the next round, None: no round may run"""
        behind = self.way[-1][1] if self.way else None
        mean = self.given / self.rounds if self.rounds else 2.8
        # with rounds of its own under way: only where the device goes on by itself, so its round is the last one and no single row of another slot came behind it
        can = [x for x in self.lanes if x.may() and (not x.way or x is behind and x is self.at)]
        return min(can, key=lambda x: x.anchor + mean * x.way - x.v, default=None)

    def submit(self):
        with self.lock:
            while len(self.way) < L.AHEAD:
                x = self.pick()
                if x is None:
                    bad = [y for y in self.lanes if y.v > y.anchor + y.way and y.anchor < y.end]
                    if bad and not self.way:
                        raise RuntimeError("no round may run: " + ", ".join(f"slot {y.slot} v {y.v}, anchor {y.anchor}, limit {y.limit}" for y in bad))
                    return
                if self.at is not x:  # nothing of x is under way, so its rows are known
                    a = x.anchor
                    self.dev.block([x.tok[a - 2], x.tok[a - 1], x.tok[a], *x.drafted], a, x.slot, x.sampling, drafts=self.k, limit=x.limit, flow=True)
                    self.at = x
                feed = self.dev.round()
                self.log(feed, (x.slot, x.anchor), len(self.way))
                self.way.append((feed, x))
                x.way += 1

    def limit(self, x, limit):
        """x's blocks have changed. The mailbox holds the limit of the lane at hand; another lane's goes there with its next rows"""
        with self.lock:
            if limit != x.limit:
                x.limit = limit
                if self.at is x:
                    self.dev.raise_limit(limit)

    def read(self, timeout_s):
        """the oldest round's line; the lock is not held while it is waited for. False: not there yet"""
        with self.lock:
            if not self.way:
                return False
            feed, x = self.way[0]
        t = self.dev.line(feed, timeout_s)
        if t is None:
            return False
        now = time.perf_counter()
        with self.lock:
            if not self.way or self.way[0][0] != feed:
                return True  # the other thread has taken it
            if self.last is not None:
                self.timed, self.took, self.longest = self.timed + 1, self.took + now - self.last, max(self.longest, now - self.last)
            acc, pos = int(t[8]), int(t[9])
            p = x.anchor + acc + 1
            if acc > len(x.drafted) or p & 0xFFFF != pos or (acc and int(t[1]) != x.drafted[acc - 1]):
                raise RuntimeError(f"line of a round does not follow the one before: slot {x.slot}, anchor {x.anchor}, drafts {x.drafted}, line {[int(v) for v in t[:10]]}")
            for i in range(acc):
                x.tok[x.anchor + 1 + i] = x.drafted[i]
            x.tok[p] = int(t[2])
            self.rounds, self.given = self.rounds + 1, self.given + acc + 1
            x.drafted = [int(v) for v in t[3 : 3 + self.k] if v != L.NONE]
            self.way.pop(0)
            x.way -= 1
            self.last = now if self.way else None
            x.anchor = p
        return True
