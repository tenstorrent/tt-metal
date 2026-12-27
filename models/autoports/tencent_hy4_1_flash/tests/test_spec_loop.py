"""The host's side of speculative decoding (tt/spec/loop.py) on a stand-in for the devices: no boards.

  python tests/test_spec_loop.py [runs]

The stand-in's memory is addressed by position as on the devices: what a pass writes at a position depends on what lies at the one before, rejected rows are really
written, and the raw keys of the sparse layers' groups have four places. Every token given out must be that of the text without speculation, whatever the drafts,
the moment at which lines are seen, and the ordinary steps in between; and an ordinary step must always find what it needs."""
import random
import sys
import time

from models.autoports.tencent_hy4_1_flash.tt.backend_api import Sampling
from models.autoports.tencent_hy4_1_flash.tt.spec import loop as L

mix = lambda *a: hash(a) & 0x7FFFFFFFFFFF
VOCAB = 120000


class Device:
    """good: chance that a draft is right; slow: chance that a line is not seen yet"""

    def __init__(self, rng, good, slow, seed, rules=True):
        self.rng, self.good, self.slow, self.seed = rng, good, slow, seed
        self.toks = {}
        self.h, self.keys, self.feed, self.todo, self.lines, self.limit = {-1: 7}, {}, 0, [], {}, 0
        self.rows, self.wrong, self.blocks, self.width = None, [], 0, 1 << 40  # width: tokens that the page table has columns for

    def write(self, pos, tok):
        """a row of a pass at pos -> its result, the token for pos + 1"""
        if pos >= L.BLOCK * self.blocks:
            self.wrong.append(f"written at {pos} with {self.blocks} blocks")
        self.h[pos] = mix(self.h.get(pos - 1, 0), tok)
        self.keys[pos // 4 % 4, pos % 4], self.toks[pos] = (pos, tok), tok
        return mix(self.h[pos], self.seed, pos + 1) % VOCAB

    def ordinary(self, pos, tok):
        self.drain()
        for q in range(pos // 4 * 4, pos):
            if self.keys.get((q // 4 % 4, q % 4), (None,))[0] != q:
                self.wrong.append(f"ordinary step at {pos}: the raw key of {q} is gone")
        return self.write(pos, tok)

    # ---- what loop.py calls. Things happen when somebody looks, in the order in which they were submitted
    def block(self, last3, pos, slot, sampling, drafts, limit):
        self.k = drafts
        self.todo.append(("block", list(last3), pos, limit))

    def raise_limit(self, limit):
        self.todo.append(("limit", limit))

    def single(self, last3, pos, slot, sampling):
        self.drain()
        if list(last3) != [self.toks.get(pos - 2), self.toks.get(pos - 1), last3[2]]:
            self.wrong.append(f"single row at {pos} with another history")
        return self.write(pos, last3[2])

    def round(self):
        self.feed += 1
        self.todo.append(("round", self.feed))
        return self.feed

    def line(self, feed, timeout_s):
        if feed not in self.lines:
            if timeout_s == 0 and self.rng.random() < self.slow:
                return None
            while feed not in self.lines:
                self.do()
        return self.lines[feed]

    def drain(self):
        while self.todo:
            self.do()

    def do(self):
        x = self.todo.pop(0)
        if x[0] == "block":
            _, last3, pos, self.limit = x
            self.rows, self.prev = [(pos, last3[2])], last3[1]
        elif x[0] == "limit":
            self.limit = x[1]
        else:
            rows = [r for r in self.rows if r[0] < self.limit]
            if not rows:
                self.wrong.append("a round without rows")
                rows = self.rows[:1]
            res = [self.write(*r) for r in rows]
            acc = 0
            while acc + 1 < len(rows) and rows[acc + 1][1] == res[acc]:
                acc += 1
            p, a = rows[acc][0] + 1, res[acc]
            if p + 3 >= self.width:
                self.wrong.append(f"the drafter's rows {p} to {p + 3} look past the page table, {self.width}")
            prev2, prev = (rows[acc - 1][1] if acc else self.prev), rows[acc][1]
            d, h, t = [], self.h[p - 1], a
            for i in range(self.k):  # the drafter: the text as it will be, with mistakes
                h = mix(h, t)
                t = mix(h, self.seed, p + 1 + i) % VOCAB
                if self.rng.random() > self.good:
                    t = (t + 1 + self.rng.randrange(VOCAB - 1)) % VOCAB
                d.append(t)
            self.rows, self.prev = [(p + i, x) for i, x in enumerate([a] + d)], prev
            line = [prev2, prev, a] + d
            line += [L.NONE] * (16 - len(line))
            line[8], line[9] = acc, p & 0xFFFF
            self.lines[x[1]] = line


table = lambda n: [5] * n + [0] * (8 - n)  # a slot's row as the adapter writes it


def text(first, n, seed):
    h, t = 7, list(first)
    for q in range(n):
        h = mix(h, t[q])
        if q + 1 >= len(t):
            t.append(mix(h, seed, q + 1) % VOCAB)
    return t


def run(i, break_rule=None, full=None, guard=True):
    """full: the text ends where the page table ends, as at max_model_len = 1,048,576: the last step reads the token before the last"""
    rng = random.Random(i)
    seed, start = rng.randrange(1 << 40), rng.randrange(3, 300)
    n = start + rng.randrange(300, 1200)
    want = text([rng.randrange(VOCAB) for _ in range(start)], n + 40, seed)
    d = Device(rng, rng.choice([0.0, 0.5, 0.75, 1.0]), rng.choice([0.0, 0.5, 1.0]), seed)
    k, full = rng.choice([1, 2, 4, 4]), i % 3 == 0 if full is None else full
    if full:
        d.width = n + 1
    s = L.Stream(d, 1, 8, drafts=k, end=n - 3 if full and guard else L.END)
    bad = []
    grow = lambda pos: pos // L.BLOCK + 1  # the plugin allocates when it schedules the step that writes there
    for q in range(start - 1):
        d.blocks = grow(q)
        d.write(q, want[q])
    pos, open_, late = start - 1, [], []  # pos: consumed by the next step
    while pos < n:
        if s.run is None:
            for _ in range(rng.randrange(0, 6)):  # ordinary steps: another user was there, or the host sampled
                d.blocks = grow(pos)
                t = d.ordinary(pos, want[pos])
                pos += 1
                if t != want[pos]:
                    bad.append(f"ordinary token {pos}")
            d.blocks = grow(pos)
            s.pages(0, 0, table(d.blocks))
            s.start([want[pos - 2], want[pos - 1], want[pos]], pos, 0, Sampling(0.9, 1))
            if break_rule:
                break_rule(s.run)
        stay = rng.choice([1, 2, 5, 30, 400])
        for _ in range(min(stay, n - pos)):
            if grow(pos) > d.blocks:
                d.blocks = grow(pos)
                s.pages(0, 0, table(d.blocks))
            open_.append(s.step())
            pos += 1
            if len(open_) > rng.choice([0, 1, 1]):  # async: the token of the step before is read after this one is submitted
                q = open_.pop(0)
                if s.token(q) != want[q[1]]:
                    bad.append(f"token {q[1]}")
        if rng.random() < 0.5:  # a request that ends: its last step is read when the next one may be running
            s.stop()
            late, open_ = late + open_, []
        while open_:
            q = open_.pop(0)
            if s.token(q) != want[q[1]]:
                bad.append(f"token {q[1]}")
        s.stop()
        while late and rng.random() < 0.7:
            q = late.pop(0)
            if s.token(q) != want[q[1]]:
                bad.append(f"late token {q[1]}")
    d.drain()
    return bad + d.wrong, pos - start, s.counts()


def threads(runs):
    """steps from one thread, results read by another, as the plugin may do it; lines take real time"""
    import queue
    import threading
    import time

    bad = 0
    for i in range(runs):
        rng, seed = random.Random(i), 5 + i
        want = text([1, 2, 3, 4], 1300, seed)
        d = Device(rng, 0.75, 0.0, seed)
        lock, slow = threading.Lock(), d.line

        def line(feed, timeout_s):
            if timeout_s:
                time.sleep(rng.random() * 2e-4)
            with lock:
                return slow(feed, timeout_s)

        one = d.round

        def submit():
            with lock:
                return one()

        d.line, d.round, d.blocks = line, submit, 6
        for q in range(3):
            d.write(q, want[q])
        s, todo, got, room = L.Stream(d, 1, 8), queue.Queue(), [], threading.Semaphore(2)

        def reader():
            while (q := todo.get()) is not None:
                got.append((q[1], s.token(q)))
                room.release()

        r = threading.Thread(target=reader)
        r.start()
        s.pages(0, 0, table(6))
        s.start(want[1:4], 3, 0)
        for _ in range(1200):
            room.acquire()
            todo.put(s.step())
        todo.put(None)
        r.join(60)
        bad += len(got) != 1200 or any(want[q] != t for q, t in got) or bool(d.wrong)
    print(f"RES {'WRONG' if bad else 'ok   '} two threads: {runs} runs of 1200 tokens, {bad} with mistakes", flush=True)
    return bad


def main(runs):
    bad = tokens = rounds = 0
    for i in range(runs):
        b, n, s = run(i)
        tokens, rounds = tokens + n, rounds + s["spec_rounds_read"]
        if b:
            bad += 1
            if bad < 5:
                print(f"RES WRONG run {i}: {len(b)}: {b[:3]}")
    print(f"RES {'ok   ' if not bad else 'WRONG'} {runs} runs, {tokens} tokens of {rounds} rounds read: {bad} runs with mistakes", flush=True)
    # does the stand-in see a broken rule?
    seen = {}
    for name in ("keys", "pages"):

        def broken(s, name=name):
            def submit():
                while len(s.way) < L.AHEAD:
                    top = s.anchor + (s.k + 1) * len(s.way)
                    if not ((name == "pages" or top < s.limit) and (name == "keys" or top + s.k <= 4 * (s.v // 4) + 15)):
                        return
                    s.way.append((s.dev.round(), 0.0))

            s.submit = submit

        seen[name] = sum(bool(run(i, broken)[0]) for i in range(60))
        print(f"RES {'ok   ' if seen[name] else 'WRONG'} without the rule about {name}: {seen[name]} of 60 runs with mistakes", flush=True)
    b = [run(i, full=True)[0] for i in range(100)]
    print(f"RES {'ok   ' if not any(b) else 'WRONG'} texts that end with the page table: {sum(map(bool, b))} of 100 with mistakes {[x[:2] for x in b if x][:2]}", flush=True)
    bad += sum(map(bool, b))
    seen["end"] = sum(bool(run(i, full=True, guard=False)[0]) for i in range(60))
    print(f"RES {'ok   ' if seen['end'] else 'WRONG'} without the rule about the table's end: {seen['end']} of 60 runs with mistakes", flush=True)
    bad += threads(8) + clock()
    raise SystemExit(bool(bad or not all(seen.values())))


def clock():
    """what Clock says of a round whose line is waited for, and of one that nobody asked for in time -> mistakes"""
    c = L.Clock(lambda: "before")
    for f in range(1, 6):
        given = time.perf_counter()
        if f == 4:
            time.sleep(0.2)
        asked = time.perf_counter()
        if f == 2:
            time.sleep(0.12)
        c.line(f, given, asked, f < 5)
    x = [(q["round"], q["wait"] >= 119, q["else"] >= 199, q["before"]) for q in c.slow]
    good = x == [(4, False, True, "before"), (2, True, False, "before")] and c.timed == 4 and c.longest >= 0.2 and 0.12 <= c.waited < 0.2
    print(f"RES {'ok   ' if good else 'WRONG'} slow rounds: {c.slow}", flush=True)
    return not good


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
