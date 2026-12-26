"""Rounds in turns for two and three slots (tt/spec/turns.py) on a stand-in for the devices: no boards.

  python tests/test_spec_turns.py [runs]

The stand-in keeps what the devices keep: a pool of blocks behind a page table, a ring and the raw keys of four groups per slot, one mailbox, one header. Everything happens in
the order in which it was submitted, page writes too, and only when somebody waits for it. A freed block goes to the next request at once, so what a round still writes for
a request that has ended meets its new owner. The driver plays the plugin: steps of changing sets of 1 to 4 rows in changing order, one step ahead, requests that end (at any
token, or with the page table) and new ones in their place, prompts read in parts between a few steps, snapshots at block edges, tokens read after the next run began.
Every token must be that of the text without speculation. Then the faults that the rules are there for, planted one by one: each has to be seen."""
import queue
import random
import sys
import threading
import time

import numpy as np

from models.autoports.tencent_hy4_1_flash.tests.test_spec_loop import VOCAB, mix
from models.autoports.tencent_hy4_1_flash.tt.backend_api import DecodeStep, Reload, Sampling
from models.autoports.tencent_hy4_1_flash.tt.spec import loop as L
from models.autoports.tencent_hy4_1_flash.tt.spec import turns as T

SLOTS, COLS, BLOCKS, RING, WINDOW = 5, 8, 30, 1024, 512
N = 100  # runs with a planted fault


class Device:
    def __init__(self, rng, good, slow):
        self.rng, self.good, self.slow = rng, good, slow  # good: per slot, the share of right drafts
        self.pool, self.ring, self.keys = {}, {}, {}  # (block, offset) -> (h, tok); (slot, pos % RING), (slot, group % 4, pos % 4) -> (pos, tok)
        self.table = [[0] * COLS for _ in range(SLOTS)]
        self.seed, self.head, self.mail, self.feed, self.todo, self.lines, self.wrong, self.end = [0] * SLOTS, None, None, 0, [], {}, [], 1 << 40

    # ---- the devices' side, in order
    def write(self, slot, pos, tok):
        b, prev = self.table[slot][pos // 256] if pos // 256 < COLS else 0, self.table[slot][max(0, pos - 1) // 256]
        if not b:
            self.wrong.append(f"slot {slot}: written at {pos} without a block")
        h = mix(self.pool.get((prev, (pos - 1) % 256), (0, 0))[0] if pos else 7, tok)
        self.pool[b, pos % 256], self.ring[slot, pos % RING], self.keys[slot, pos // 4 % 4, pos % 4] = (h, tok), (pos, tok), (pos, tok)
        return mix(h, self.seed[slot], pos + 1) % VOCAB

    def do(self):
        what, *a = self.todo.pop(0)
        if what == "pages":
            self.table[a[0]] = a[1]
        elif what == "text":
            slot, start, toks, self.seed[slot] = a
            for i, t in enumerate(toks):
                self.write(slot, start + i, t)
        elif what == "window":
            slot, pos, toks = a
            lost = [q for q in range(max(0, pos - WINDOW), pos) if self.ring.get((slot, q % RING)) != (q, toks[q])]
            if lost:
                self.wrong.append(f"slot {slot}: snapshot at {pos}, the ring has lost {len(lost)} rows from {lost[0]} on")
        elif what == "block":
            self.head, self.mail = dict(slot=a[0], rows=a[1], prev=a[2], k=a[3]), a[4]
        elif what == "limit":
            self.mail = a[0]
        else:
            self.round(*a)

    def round(self, feed):
        h = self.head
        if h is None:
            self.wrong.append("a round without a header")
            h = self.head = dict(slot=0, rows=[(0, 0)], prev=0, k=3)
        rows = [r for r in h["rows"] if r[0] < self.mail]
        if not rows:
            self.wrong.append("a round without rows")
            rows = h["rows"][:1]
        res = [self.write(h["slot"], *r) for r in rows]
        acc = 0
        while acc + 1 < len(rows) and rows[acc + 1][1] == res[acc]:
            acc += 1
        p, a = rows[acc][0] + 1, res[acc]
        if p + 3 >= self.end:
            self.wrong.append(f"the drafter's rows {p} to {p + 3} look past the page table")
        line = [rows[acc - 1][1] if acc else h["prev"], rows[acc][1], a]
        g, t = self.pool[self.table[h["slot"]][(p - 1) // 256], (p - 1) % 256][0], a
        for i in range(h["k"]):
            g = mix(g, t)
            t = mix(g, self.seed[h["slot"]], p + 1 + i) % VOCAB
            if self.rng.random() > self.good[h["slot"]]:
                t = (t + 1 + self.rng.randrange(VOCAB - 1)) % VOCAB
            line.append(t)
        h["rows"], h["prev"] = [(p + i, x) for i, x in enumerate(line[2:])], line[1]
        line += [L.NONE] * (16 - len(line))
        line[8], line[9] = acc, p & 0xFFFF
        self.lines[feed] = line

    def drain(self):
        while self.todo:
            self.do()

    # ---- what turns.py and loop.py call
    def block(self, tokens, pos, slot, sampling, drafts, limit, flow=False):
        t = [int(x) for x in tokens]
        self.todo.append(("block", slot, [(pos + i, x) for i, x in enumerate(t[2:])], t[1], drafts, limit))

    def raise_limit(self, limit):
        self.todo.append(("limit", limit))

    def single(self, last3, pos, slot, sampling):
        self.drain()
        self.head = None
        return self.write(slot, pos, last3[2])

    def round_(self):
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


class Dev(Device):
    """round() is the caller's, the devices' own is do()'s"""

    def do(self):
        if self.todo[0][0] == "round":
            Device.round(self, self.todo.pop(0)[1])
        else:
            Device.do(self)

    def round(self):
        return self.round_()


class Request:
    def __init__(self, rng, slot, longest, near):
        """near: the prompts end shortly before a block's end, so slots that run together cross the edges within a few tokens of each other"""
        self.slot, self.seed, n = slot, rng.randrange(1 << 40), rng.choice([longest, rng.randrange(40, longest)])
        self.prompt = rng.randrange(3, min(600, n - 20))
        if near and n > 280:
            self.prompt = 256 * rng.randrange(0, (n - 20) // 256) + 225 + rng.randrange(14)
        self.ids, h = [rng.randrange(VOCAB) for _ in range(self.prompt)], 7
        for q in range(n - 1):
            h = mix(h, self.ids[q])
            if q + 1 >= len(self.ids):
                self.ids.append(mix(h, self.seed, q + 1) % VOCAB)
        self.n, self.pos, self.blocks = n, self.prompt - 1, []  # n: tokens in all, pos: consumed by the next step


def run(i, users=2, full=None, end=True, near=None):
    rng = random.Random(i)
    near = rng.random() < 0.3 if near is None else near
    early = rng.choice([0, 0, 1, 12, 60])  # a page is there so many tokens before it is needed
    full = rng.random() < 0.4 if full is None else full
    width = rng.randrange(300, 900) if full else COLS * 256  # tokens that the page table has room for; texts are as long at most
    d = Dev(rng, [rng.choice([0.0, 0.5, 0.8, 1.0]) for _ in range(SLOTS)], rng.choice([0.0, 0.5, 1.0]))
    s = L.Stream(d, SLOTS, COLS + 1, drafts=rng.choice([1, 3, 3, 4]), end=width - 4 if full and end else L.END, users=users)
    d.end = width if full else 1 << 40
    free, live, late, bad, tokens = list(range(1, BLOCKS)), {}, [], [], 0

    def pages(r, upto):
        while len(r.blocks) * 256 <= upto:
            r.blocks.append(free.pop(0))
        row = r.blocks + [0] * (COLS - len(r.blocks))
        d.todo.append(("pages", r.slot, row))
        s.pages(r.slot, 0, row)

    def prefill(r, start, stop, last):  # as DeviceBackend.prefill
        s.stop()
        (s.reading.discard if last else s.reading.add)(r.slot)
        pages(r, stop - 1)
        d.todo.append(("text", r.slot, start, r.ids[start:stop], r.seed))

    def read(q, rows):
        t = s.token(q)
        for (r, n), x in zip(rows, t if isinstance(t, list) else [t]):
            if x != r.ids[n]:
                bad.append(f"slot {r.slot}: token {n} of {r.n}")

    def drive(rows, steps):
        """the plugin's steps for these rows"""
        nonlocal tokens
        B, open_ = 1 if len(rows) == 1 else 16, []
        rl = Reload(np.array([r.slot for r in rows] + [-1] * (B - len(rows))), np.array([r.pos for r in rows] + [-1] * (B - len(rows))), np.zeros((B, 3), np.int64), [Sampling(0.9, r.seed) for r in rows] + [Sampling(0.0, 0)] * (B - len(rows)))
        for j, r in enumerate(rows):
            rl.last3[j] = r.ids[r.pos - 2 : r.pos + 1]
        for k in range(min([steps] + [r.n - 1 - r.pos for r in rows])):
            for r in rows:
                if min(r.pos + early, r.n - 1) >= 256 * len(r.blocks):
                    pages(r, min(r.pos + early, r.n - 1))
            q = s.decode(DecodeStep(B, "token", None if k else rl))
            if q is None:
                d.drain()
                for r in rows:
                    for p in range(r.pos // 4 * 4, r.pos):
                        if d.keys.get((r.slot, p // 4 % 4, p % 4)) != (p, r.ids[p]):
                            bad.append(f"slot {r.slot}: ordinary step at {r.pos}, the raw key of {p} is gone")
                    if d.write(r.slot, r.pos, r.ids[r.pos]) != r.ids[r.pos + 1]:
                        bad.append(f"slot {r.slot}: ordinary token {r.pos + 1}")
            else:
                open_.append((q, [(r, r.pos + 1) for r in rows]))
            for r in rows:
                r.pos += 1
            tokens += len(rows)
            if len(open_) > rng.choice([0, 1, 1]):
                read(*open_.pop(0))
            if rng.random() < 0.02:  # a snapshot at the last block edge while rounds are under way
                r = rng.choice(rows)
                d.todo.append(("window", r.slot, r.pos // 256 * 256, r.ids))
        if rng.random() < 0.5:
            late.extend(open_)
        else:
            for q in open_:
                read(*q)

    for _ in range(14):
        for slot in range(SLOTS - 1):  # new requests; their prompts in parts, steps of the others in between
            if slot not in live and len(free) > COLS and rng.random() < 0.7:
                r = Request(rng, slot, min(width, 1700), near)
                cuts = [0] + sorted({c * 256 for c in range(1, (r.prompt - 1) // 256 + 1) if rng.random() < 0.5}) + [r.prompt - 1]
                for a, b in zip(cuts, cuts[1:]):
                    prefill(r, a, b, b == cuts[-1])
                    go = [x for x in live.values() if x.pos < x.n - 1]
                    if b != cuts[-1] and go:
                        drive(rng.sample(go, min(len(go), rng.choice([1, 2, 2]))), 3)
                live[slot] = r
        go = [x for x in live.values() if x.pos < x.n - 1]
        if go:
            drive(rng.sample(go, min(len(go), rng.choice([1, 2, 2, 2, 3, 4]))), rng.choice([1, 2, 5, 30, 400]))
        while late and rng.random() < 0.7:
            read(*late.pop(0))
        for slot, r in list(live.items()):
            if r.pos >= r.n - 1 or rng.random() < 0.1:  # it ends, or its client hangs up
                late = [q for q in late if not read(*q)]
                d.todo.append(("window", slot, r.pos // 256 * 256, r.ids))
                s.release(slot)
                free = r.blocks + free  # the next request takes them first
                del live[slot]
    for q in late:
        read(*q)
    s.stop()
    d.drain()
    return bad + d.wrong, tokens, s.counts()


def faults():
    """name -> (what it replaces, by what)"""
    may, limit, pick = T.Lane.may, T.Turns.limit, T.Turns.pick

    def no_block(self):
        self.at = next((x for x in self.lanes if self.at and x is not self.at), self.at) if self.way else self.at
        return pick(self)

    def eager(self):
        behind = self.way[-1][1] if self.way else None
        return min((x for x in self.lanes if x.may() and (not x.way or x is behind)), key=lambda x: x.anchor + 2.8 * x.way - x.v, default=None)

    def everywhere(self, x, n):
        x.limit = n
        self.dev.raise_limit(n)

    return {
        "raw keys": [(T.Lane, "may", lambda x: x.anchor + (x.k + 1) * x.way < x.limit)],
        "pages": [(T.Lane, "may", lambda x: x.anchor + (x.k + 1) * x.way + x.k <= 4 * (x.v // 4) + 15)],
        "a limit goes into the mailbox of another slot's rows": [(T.Turns, "limit", everywhere)],
        "a slot's new limit is forgotten": [(T.Turns, "limit", lambda self, x, n: None)],
        "the header belongs to another slot": [(T.Turns, "pick", no_block)],
        "a slot goes on by itself behind another one's single row": [(T.Turns, "pick", eager)],
    }


def tried(i, **k):
    try:
        return run(i, **k)
    except (RuntimeError, AssertionError, KeyError, IndexError) as e:
        return [f"{type(e).__name__}: {str(e)[:160]}"], 0, {}


def threads(runs, users):
    """steps from one thread, results read by another, as in the plugin; lines take real time. Both threads read lines"""
    bad = []
    for i in range(runs):
        rng = random.Random(i)
        d = Dev(rng, [rng.choice([0.0, 0.5, 0.8, 1.0]) for _ in range(SLOTS)], 0.5)
        lock = threading.RLock()
        for name in ("block", "raise_limit", "round", "line"):

            def locked(*a, f=getattr(d, name), wait=name == "line", **k):
                if wait and a[1]:
                    time.sleep(rng.random() * 2e-4)
                with lock:
                    return f(*a, **k)

            setattr(d, name, locked)
        s, todo, got, room = L.Stream(d, SLOTS, COLS + 1, users=users), queue.Queue(), [], threading.Semaphore(2)
        reqs = [Request(rng, slot, 1700, False) for slot in range(users)]
        for j, r in enumerate(reqs):
            r.blocks = list(range(1 + 7 * j, 8 + 7 * j))
            d.todo.append(("pages", r.slot, r.blocks + [0]))
            s.pages(r.slot, 0, r.blocks + [0])
            d.todo.append(("text", r.slot, 0, r.ids[: r.pos], r.seed))
        n = min(r.n - 1 - r.pos for r in reqs)

        def reader():
            try:
                while (q := todo.get()) is not None:
                    got.append(s.token(q))
                    room.release()
            except Exception as e:
                bad.append(f"{type(e).__name__}: {e}")
                room.release(1 << 20)

        t = threading.Thread(target=reader)
        t.start()
        rl = Reload(np.array([r.slot for r in reqs] + [-1] * (16 - users)), np.array([r.pos for r in reqs] + [-1] * (16 - users)), np.zeros((16, 3), np.int64), [Sampling(0.9, r.seed) for r in reqs])
        for j, r in enumerate(reqs):
            rl.last3[j] = r.ids[r.pos - 2 : r.pos + 1]
        for k in range(n):
            room.acquire()
            todo.put(s.decode(DecodeStep(16, "token", None if k else rl)))
        todo.put(None)
        t.join(60)
        if len(got) != n or any(x != r.ids[r.pos + 1 + k] for k, row in enumerate(got) for r, x in zip(reqs, row)):
            bad.append(f"run {i}: {len(got)} of {n} steps read, or wrong tokens")
        bad += d.wrong
    print(f"RES {'WRONG' if bad else 'ok   '} two threads, {users} in turns: {runs} runs, {len(bad)} mistakes {bad[:2]}", flush=True)
    return len(bad)


def main(runs):
    fail = 0
    for users in (1, 2, 3):
        bad = tokens = starts = given = rounds = 0
        for i in range(runs):
            b, n, c = tried(i, users=users)
            tokens, starts, rounds, given = tokens + n, starts + c.get("spec_starts_turns", 0), rounds + c.get("spec_rounds_read", 0), given + c.get("spec_tokens_given", 0)
            bad += bool(b)
            if b and bad < 4:
                print(f"RES WRONG users {users}, run {i}: {len(b)}: {b[:3]}")
        print(f"RES {'ok   ' if not bad else 'WRONG'} up to {users} in turns: {runs} runs, {tokens} tokens, {given} by rounds ({rounds} read), {starts} starts in turns: {bad} runs with mistakes", flush=True)
        fail += bad + (users > 1 and not starts)
    fail += threads(12, 2) + threads(12, 3)
    for users in (2, 3):
        for name, patch in faults().items():
            if users == 2 and "single row" in name:
                continue  # cannot happen with two: a single row waits for all rounds before it, and the other slot could not have had one more, or it would be under way
            old = [(c, a, getattr(c, a)) for c, a, _ in patch]
            for c, a, f in patch:
                setattr(c, a, f)
            how = dict(full=True) if "single row" in name else dict(near=True) if "mailbox" in name else {}
            r = [tried(i, users=users, **how)[0] for i in range(N)]
            for c, a, f in old:
                setattr(c, a, f)
            n = sum(map(bool, r))
            print(f"RES {'ok   ' if n else 'WRONG'} planted, {users} in turns, {name}: {n} of {N} runs with mistakes, e.g. {next((x[0] for x in r if x), '-')}", flush=True)
            fail += not n
        n = sum(bool(tried(i, users=users, full=True, end=False)[0]) for i in range(N))
        print(f"RES {'ok   ' if n else 'WRONG'} planted, {users} in turns, no end before the page table's: {n} of {N} runs with mistakes", flush=True)
        fail += not n
    print("RES", "FAIL" if fail else "PASS")
    raise SystemExit(bool(fail))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
