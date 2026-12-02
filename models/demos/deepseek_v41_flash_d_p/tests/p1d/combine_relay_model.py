# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""CPU model of routed_experts_combine's 1D relay protocol (relpf/P1D_COMBINE_DESIGN.md).

Every chip's port writers (rows, credit snapshots, ring layouts, line-mate barrier, relay forwarding, hop-credit
returns, FIN and the exit waits) and accumulators are stepped by a seeded random scheduler; fabric packets get random
delays but stay FIFO per (sender connection, next receiver), as the fabric delivers. Checks:
  - no deadlock (every core exits within the step bound),
  - every row is summed exactly once at its home accumulator,
  - nothing lands on a core before it zeroed its state or after it exited,
  - credit / hop-credit snapshots are monotonic, relay sub-rings never overflow,
  - a relay port never forwards before its barrier, and every write's hop goes to a line-mate of its sender.
Run: python combine_relay_model.py [--seeds N]
"""
import argparse
import heapq
import random
from collections import defaultdict

XP, XM, YP, YM = 0, 1, 2, 3


class Topo:
    def __init__(self, R, C, wrap_x, wrap_y, x_first=True):
        self.R, self.C, self.wx, self.wy, self.x_first = R, C, wrap_x and C > 2, wrap_y and R > 2, x_first
        self.N = R * C

    def rc(self, i):
        return divmod(i, self.C)

    def idx(self, r, c):
        return r * self.C + c

    def axis_dir(self, a, b, n, wrap, plus, minus):
        """shortest direction from a to b on an n-line / ring (tie: +) and its hops"""
        if not wrap:
            return (plus, b - a) if b > a else (minus, a - b)
        f = (b - a) % n
        bk = (a - b) % n
        return (plus, f) if f <= bk else (minus, bk)

    def first_hop(self, s, t):
        (rs, cs), (rt, ct) = self.rc(s), self.rc(t)
        if (cs != ct) and (self.x_first or rs == rt):
            return self.axis_dir(cs, ct, self.C, self.wx, XP, XM)[0]
        return self.axis_dir(rs, rt, self.R, self.wy, YP, YM)[0]

    def hops_along(self, s, t, d):
        """hops from s to t moving in direction d (t on s's line in that axis)"""
        (rs, cs), (rt, ct) = self.rc(s), self.rc(t)
        if d in (XP, XM):
            assert rs == rt
            n, wrap, a, b = self.C, self.wx, cs, ct
        else:
            assert cs == ct
            n, wrap, a, b = self.R, self.wy, rs, rt
        k = (b - a) if d in (XP, YP) else (a - b)
        k = k % n if wrap else k
        assert k > 0, (s, t, d)
        return k

    def on_line(self, s, t, d):
        (rs, cs), (rt, ct) = self.rc(s), self.rc(t)
        return rs == rt if d in (XP, XM) else cs == ct

    def neighbour(self, i, d):
        r, c = self.rc(i)
        if d in (XP, XM):
            c2 = c + (1 if d == XP else -1)
            if self.wx:
                c2 %= self.C
            return self.idx(r, c2) if 0 <= c2 < self.C else None
        r2 = r + (1 if d == YP else -1)
        if self.wy:
            r2 %= self.R
        return self.idx(r2, c) if 0 <= r2 < self.R else None

    def route(self, s, t):
        """(leg1 dir, leg1 target, turn or None, leg2 dir)"""
        d1 = self.first_hop(s, t)
        if self.on_line(s, t, d1):
            return d1, t, None, None
        (rs, cs), (rt, ct) = self.rc(s), self.rc(t)
        T = self.idx(rs, ct) if d1 in (XP, XM) else self.idx(rt, cs)
        d2 = self.first_hop(T, t)
        assert self.on_line(T, t, d2) and (d2 in (XP, XM)) != (d1 in (XP, XM))
        return d1, T, T, d2

    def line_mates(self, i):
        r, c = self.rc(i)
        return [self.idx(r, x) for x in range(self.C) if x != c] + [self.idx(y, c) for y in range(self.R) if y != r]

    def pos_on_line(self, i, axis_x):
        r, c = self.rc(i)
        return c if axis_x else r


class Fail(Exception):
    pass


class Sim:
    def __init__(self, topo, L=2, A=4, depth=2, Dr=2, rows_per_chip=40, seed=0, delay=(1, 30), step_bound=400000):
        self.t, self.L, self.A, self.depth, self.Dr = topo, L, A, depth, Dr
        self.rng = random.Random(seed)
        self.delay = delay
        self.step_bound = step_bound
        N = topo.N
        self.now = 0
        self.events = []  # (time, seq, fn)
        self.seq = 0
        self.fifo_last = {}  # (sender key, receiver key) -> last arrival time
        # rows: (src, home, o, id)
        self.rows = []
        for s in range(N):
            for k in range(rows_per_chip):
                h = self.rng.randrange(N)
                self.rows.append((s, h, self.rng.randrange(A), len(self.rows)))
        self.summed = defaultdict(int)
        # ports
        self.ports = {}
        for c in range(N):
            for d in (XP, XM, YP, YM):
                if topo.neighbour(c, d) is not None:
                    for l in range(L):
                        self.ports[(c, d, l)] = Port(self, c, d, l)
        self.accs = {(c, o): Acc(self, c, o) for c in range(N) for o in range(A)}
        # each chip starts the op at its own time (its previous op still owns the arena before that)
        self.start = [self.rng.randint(0, 300) for _ in range(N)]
        # rows into the ports' injection queues (local ones straight to the accumulator's local list)
        for r in self.rows:
            s, h, o, _ = r
            if s == h:
                self.accs[(h, o)].local.append(r)
            else:
                d = topo.first_hop(s, h)
                l = (o + s + h) % L
                self.ports[(s, d, l)].inj.append(r)
        # expected rows per accumulator per source
        for r in self.rows:
            s, h, o, _ = r
            if s != h:
                self.accs[(h, o)].expect[s] += 1
        # static relay sets: per source port, the relay rings (T, d2) it may use; per relay port, its sources
        for (c, d, l), p in self.ports.items():
            for t in range(N):
                if t == c or topo.first_hop(c, t) != d:
                    continue
                d1, tgt, T, d2 = topo.route(c, t)
                if T is not None:
                    p.relay_rings.add((T, d2))
                    self.ports[(T, d2, l)].relay_sources.add(c)
        for p in self.ports.values():
            # the X port on T facing each of its relay ports' sources returns their hop credits
            for s in p.relay_sources:
                ret = self.ports[(p.chip, topo.first_hop(p.chip, s), p.l)]
                ret.expected_fins += 1
                p.returner[s] = ret
        for p in self.ports.values():
            p.init()

    # ----- event plumbing
    def at(self, time, fn):
        self.seq += 1
        heapq.heappush(self.events, (time, self.seq, fn))

    def fabric_send(self, sender, receiver_key, fn, sender_chip, receiver_chip, d):
        """one leg from sender_chip along d to receiver_chip (must be on the line): FIFO per (sender, receiver)"""
        if not self.t.on_line(sender_chip, receiver_chip, d):
            raise Fail(f"leg {sender_chip}->{receiver_chip} dir {d} is off its line")
        self.t.hops_along(sender_chip, receiver_chip, d)
        if receiver_chip not in self.t.line_mates(sender_chip):
            raise Fail("not a line-mate")
        arr = self.now + self.rng.randint(*self.delay)
        k = (sender, receiver_key)
        arr = max(arr, self.fifo_last.get(k, 0) + 1)
        self.fifo_last[k] = arr
        self.at(arr, fn)

    def run(self):
        procs = list(self.ports.values()) + list(self.accs.values())
        steps = 0
        while True:
            while self.events and self.events[0][0] <= self.now:
                _, _, fn = heapq.heappop(self.events)
                fn()
            live = [p for p in procs if not p.exited]
            if not live and not self.events:
                break
            self.rng.shuffle(live)
            for p in live:
                if self.rng.random() < 0.7:
                    p.step()
            self.now += 1
            steps += 1
            if steps > self.step_bound:
                stuck = [p for p in procs if not p.exited]
                raise Fail(f"deadlock: {len(stuck)} cores live after {steps} steps, e.g. {stuck[:4]}")
        for r in self.rows:
            if self.summed[r[3]] != 1:
                raise Fail(f"row {r} summed {self.summed[r[3]]} times")
        return steps


class Acc:
    """an accumulator (chip, o): takes landed rows from its per-source rings, credits the home port facing the source"""

    def __init__(self, sim, chip, o):
        self.sim, self.chip, self.o = sim, chip, o
        self.local = []
        self.expect = defaultdict(int)
        self.ring = defaultdict(list)  # source -> landed rows
        self.taken = defaultdict(int)
        self.exited = False
        self.zeroed = False

    def __repr__(self):
        return f"Acc{self.chip}.{self.o}"

    def land(self, src, row):
        if not self.zeroed:
            raise Fail(f"row landed on {self} before its zeroing")
        if self.exited:
            raise Fail(f"row landed on {self} after exit")
        if len(self.ring[src]) >= self.sim.depth:
            raise Fail(f"landing ring overflow at {self} from {src}")
        self.ring[src].append(row)

    def step(self):
        s = self.sim
        if not self.zeroed:
            if s.now >= s.start[self.chip]:
                self.zeroed = True
            return
        if self.local:
            r = self.local.pop()
            s.summed[r[3]] += 1
            return
        for src in list(self.ring):
            if self.ring[src]:
                r = self.ring[src].pop(0)
                s.summed[r[3]] += 1
                self.taken[src] += 1
                home_port = s.ports[(self.chip, s.t.first_hop(self.chip, src), (self.o + src + self.chip) % s.L)]
                home_port.rtot[src] += 1  # (a local NoC inc)
                home_port.ctr[(src, self.o)] += 1
                return
        if all(self.taken[x] == n for x, n in self.expect.items()):
            self.exited = True


class Port:
    def __init__(self, sim, chip, d, l):
        self.sim, self.chip, self.d, self.l = sim, chip, d, l
        self.inj = []
        self.relay_rings = set()  # (T, d2) this port feeds
        self.relay_sources = set()  # sources feeding my relay sub-rings
        self.returner = {}  # source -> X port on my chip that returns its hop credits
        self.expected_fins = 0
        self.exited = False
        self.phase = "zero"

    def __repr__(self):
        return f"Port{self.chip}.{'XxYy'[self.d]}{self.l}({self.phase})"

    def init(self):
        s, t = self.sim, self.sim.t
        N = t.N
        self.line_mates = t.line_mates(self.chip)
        self.bar = 0
        # sources whose credits I return: first_hop(me, src) == my dir
        self.src_ports = {
            x: s.ports[(x, t.first_hop(x, self.chip), self.l)]
            for x in range(N)
            if x != self.chip and t.first_hop(self.chip, x) == self.d
        }
        self.rtot = defaultdict(int)  # rows consumed per source (accumulators increment)
        self.ctr = defaultdict(int)  # per (source, o)
        self.rdone = defaultdict(int)
        self.cred = {}  # (home, o) -> cumulative credits received
        self.used = defaultdict(int)
        self.layout_rx = set()  # homes whose layouts arrived
        self.lay_pend = set(self.src_ports)
        self.lay_time = {x: self.sim.rng.randint(0, 50) for x in self.src_ports}
        # relay state
        self.rsent = defaultdict(int)  # (T, d2) -> slots sent
        self.rcred = defaultdict(int)  # (T, d2) -> hop credits received (cumulative)
        self.sub = defaultdict(list)  # source -> landed relay slots (FIFO)
        self.fin_seen = set()
        self.pending_free = []  # forwarded, not flushed: (source,)
        self.consumed = defaultdict(int)  # (source, d2) -> consumed (relay ports on my chip increment) [returner]
        self.returned = defaultdict(int)
        self.fins = 0
        self.ret_snap_last = {}
        self.fin_to_send = None

    # ----- receive side
    def check_live(self, what):
        if self.phase == "zero":
            raise Fail(f"{what} landed on {self} before its zeroing")
        if self.exited:
            raise Fail(f"{what} landed on {self} after its exit")

    def rx_credit(self, home, snap):
        self.check_live("credit")
        for o, v in snap.items():
            if v < self.cred.get((home, o), 0):
                raise Fail(f"credit snapshot went backwards at {self}")
            self.cred[(home, o)] = v

    def rx_layout(self, home):
        self.check_live("layout")
        self.layout_rx.add(home)

    def rx_relay(self, src, desc):
        self.check_live("relay slot")
        if len(self.sub[src]) >= self.sim.Dr:
            raise Fail(f"relay sub-ring overflow at {self} from {src}")
        self.sub[src].append(desc)

    def rx_hop_credit(self, T, d2, v):
        self.check_live("hop credit")
        if v < self.rcred[(T, d2)]:
            raise Fail("hop credit went backwards")
        self.rcred[(T, d2)] = v

    def rx_bar(self):
        self.bar += 1  # (a persistent word: an inc may land while this core still zeroes)

    # ----- send side
    def emit(self, dst_chip, deliver, kind):
        """send one packet toward dst_chip; deliver(at_chip) runs at the final chip. False: no relay room"""
        s, t = self.sim, self.sim.t
        d1, tgt, T, d2 = t.route(self.chip, dst_chip)
        assert d1 == self.d, (self, dst_chip)
        if T is None:
            s.fabric_send(self, ("chip", dst_chip, kind), deliver, self.chip, dst_chip, d1)
            return True
        k = (T, d2)
        if self.rsent[k] - self.rcred[k] >= s.Dr:
            return False
        self.rsent[k] += 1
        relay = s.ports[(T, d2, self.l)]
        me = self.chip
        s.fabric_send(self, ("relay", T, d2), lambda: relay.rx_relay(me, (dst_chip, deliver, kind)), me, T, d1)
        return True

    def service(self):
        """relay forward + flush + hop-credit returns; one action at most"""
        s, t = self.sim, self.sim.t
        if self.bar < len(self.line_mates):
            return False
        # flush: free forwarded slots, credit the returning X port
        if self.pending_free and s.rng.random() < 0.5:
            for src in self.pending_free:
                self.returner[src].consumed[(src, self.d)] += 1
            self.pending_free = []
            return True
        for src in list(self.sub):
            if self.sub[src]:
                dst, deliver, kind = self.sub[src].pop(0)
                if kind == "fin":
                    self.fin_seen.add(src)
                    self.pending_free.append(src)
                    return True
                s.fabric_send(self, ("chip", dst, kind), deliver, self.chip, dst, self.d)
                self.pending_free.append(src)
                return True
        # hop-credit return (I am the X port facing these sources on my link)
        for (src, d2), v in self.consumed.items():
            if v != self.returned[(src, d2)]:
                if src not in self.line_mates or t.first_hop(self.chip, src) != self.d:
                    raise Fail("hop credit returned by the wrong port")
                srcp = s.ports[(src, t.first_hop(src, self.chip), self.l)]
                T = self.chip
                s.fabric_send(
                    self,
                    ("hc", src),
                    lambda srcp=srcp, T=T, d2=d2, v=v: srcp.rx_hop_credit(T, d2, v),
                    self.chip,
                    src,
                    self.d,
                )
                self.returned[(src, d2)] = v
                return True
        return False

    def give_back(self):
        for src, sp in self.src_ports.items():
            if self.rtot[src] != self.rdone[src]:
                snap = {
                    o: self.ctr[(src, o)] for o in range(self.sim.A) if (o + src + self.chip) % self.sim.L == self.l
                }
                me = self.chip
                if self.emit(src, lambda sp=sp, me=me, snap=snap: sp.rx_credit(me, snap), "cred"):
                    self.rdone[src] = self.rtot[src]
                    return True
        return False

    def send_layouts(self):
        for src in sorted(self.lay_pend):
            if self.sim.now >= self.lay_time[src]:
                sp, me = self.src_ports[src], self.chip
                if self.emit(src, lambda sp=sp, me=me: sp.rx_layout(me), "lay"):
                    self.lay_pend.discard(src)
                    return True
        return False

    def send_row(self):
        s = self.sim
        for i, r in enumerate(self.inj[:32]):
            src, h, o, _ = r
            if h not in self.layout_rx:
                continue
            if self.sim.depth + self.cred.get((h, o), 0) - self.used[(h, o)] < 1:
                continue
            acc = s.accs[(h, o)]
            if self.emit(h, lambda acc=acc, src=src, r=r: acc.land(src, r), "row"):
                self.used[(h, o)] += 1
                self.inj.pop(i)
                return True
        return False

    def step(self):
        s, t = self.sim, self.sim.t
        if self.phase == "zero":
            if s.now < s.start[self.chip]:
                return
            self.phase = "gate"  # (zeroed: wait for the chip's zero gate)
            return
        if self.phase == "gate":
            mine = [p for p in s.ports.values() if p.chip == self.chip]
            if not all(p.phase != "zero" for p in mine) or not all(s.accs[(self.chip, o)].zeroed for o in range(s.A)):
                return
            self.phase = "bar_send"
            # (port facing each line-mate increments every port core there: here one inc per port core)
            self.bar_targets = [
                (x, d, l)
                for x in self.line_mates
                if t.first_hop(self.chip, x) == self.d and self.l == 0
                for (d, l) in [(dd, ll) for dd in (XP, XM, YP, YM) for ll in range(s.L)]
                if (x, d, l) in s.ports
            ]
            return
        if self.phase == "bar_send":
            if self.bar_targets:
                x, d, l = self.bar_targets.pop()
                tgt = s.ports[(x, d, l)]
                s.fabric_send(self, ("bar", x), tgt.rx_bar, self.chip, x, self.d)
                return
            self.phase = "bar_wait"
            return
        if self.phase == "bar_wait":
            if self.bar >= len(self.line_mates):  # (no service: a relay must not forward before its barrier)
                self.phase = "main"
            return
        if self.phase == "main":
            done = not self.inj and all(self.rtot[x] == self.rdone[x] for x in self.src_ports) and not self.lay_pend
            if done and all(s.accs[(self.chip, o)].exited for o in range(s.A)):
                # (the real loop ends on the plan's n_ret: every row homed here from my sources consumed)
                self.phase = "fin"
                self.fin_to_send = sorted(self.relay_rings)
                return
            if self.service():
                return
            if self.give_back() or self.send_layouts() or self.send_row():
                return
            return
        if self.phase == "fin":
            if self.service():
                return
            if self.fin_to_send:
                T, d2 = self.fin_to_send[0]
                k = (T, d2)
                if self.rsent[k] - self.rcred[k] < s.Dr:
                    self.rsent[k] += 1
                    relay, me = s.ports[(T, d2, self.l)], self.chip
                    s.fabric_send(
                        self,
                        ("relay", T, d2),
                        lambda relay=relay, me=me: relay.rx_relay(me, (None, None, "fin")),
                        me,
                        T,
                        self.d,
                    )
                    self.fin_to_send.pop(0)
                return
            self.phase = "rdrain"
            return
        if self.phase == "rdrain":
            if all(self.rcred[k] == self.rsent[k] for k in self.relay_rings):
                self.phase = "drain"
            else:
                self.service()
            return
        if self.phase == "drain":
            ok = all(self.cred.get((h, o), 0) == n for (h, o), n in self.used.items())
            ok = ok and all(x in self.layout_rx for x in self.src_ports)  # (the layout fence)
            if ok:
                self.phase = "relay_end"
            else:
                self.service()
            return
        if self.phase == "relay_end":
            if self.fin_seen >= self.relay_sources and not any(self.sub.values()) and not self.pending_free:
                self.phase = "ret_end"
            else:
                self.service()
            return
        if self.phase == "ret_end":
            fins = sum(
                1
                for p in s.ports.values()
                if p.chip == self.chip
                for src in p.fin_seen
                if p.returner.get(src) is self and src not in p.pending_free
            )
            if fins == self.expected_fins and all(self.returned[k] == v for k, v in self.consumed.items()):
                self.exited = True
                self.phase = "exit"
            else:
                self.service()
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    cases = [
        ("8x4 ring x-first", Topo(8, 4, True, True)),
        ("8x4 line x-first", Topo(8, 4, False, False)),
        ("4x8 ring x-first", Topo(4, 8, True, True)),
        ("8x4 ring y-first", Topo(8, 4, True, True, x_first=False)),
        ("2x4 ring", Topo(2, 4, True, True)),
    ]
    for name, topo in cases:
        worst = 0
        for seed in range(a.seeds):
            for Dr, depth in ((1, 1), (2, 2), (4, 3)):
                sim = Sim(topo, Dr=Dr, depth=depth, seed=seed * 7 + Dr, delay=(1, 1 + seed % 40))
                worst = max(worst, sim.run())
        print(f"PASS {name}: {a.seeds} seeds x 3 (Dr, depth) configs, max steps {worst}")


if __name__ == "__main__":
    main()
