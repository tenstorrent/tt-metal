#!/usr/bin/env python3
"""Protocol model + fuzzer of routed_experts_combine's 1D relay (combine_port_writer.cpp, relay1d).

pone hang track, 2026-12-03. Discrete-event simulation of every port core of an R x C FABRIC_1D_RING mesh (L links),
over several back-to-back combine calls, with random delays. It follows the kernel's control flow
(ssinghal/pone 1e823785e97, combine_port_writer.cpp line numbers in brackets):

  start [161-423]: zero the state block [0, RINGS) -> count in on the chip's zero gate -> DRAM reads (plan, header
         cache) -> wait_released -> conn.open -> relay slot flag zeroing [396-403] -> barrier incs (link-0 ports, to
         every port core of each line-mate in that direction) -> barrier spin (line-mates only)
  main loop [854-905]: relay_step / give_back_relay(false) / give_back (e2e credits) / send_layouts / rows (each needs
         its home's ring layout) / flush (relay_release after the sends' L1 reads are done) / idle give_back(all) /
         idle give_back_relay(all)
  end [906-996]: FIN into every ring (room first) -> wait every hop credit -> drain (e2e credits) -> fence (layouts)
         -> relay port: every FIN taken and released -> returning port: every FIN counted and every consumed slot
         returned.
  Hop credits: relay port -> NoC inc rcons[m] on the returning port after the flush -> cumulative 16 B snapshot to
  the source port's rcred[k]. FINs: counted on the returning port after an atomic barrier.

Checks: rows land exactly once; no write lands in L1 that is zeroed later in the same call (lost write); no write
lands after its core finished the call; credit snapshots monotonic; no landed relay slot overwritten; no relay slot
re-written before its forward's L1 read finished; no deadlock (no progress for --hang-us of simulated time).

Variants:
  --fix none        the kernel as is: relay slot flags zeroed after wait_released + conn.open, by the relay port
  --fix zero_first  relay slot flags zeroed BEFORE the port core counts in on the zero gate (the proposed fix)
  --fix nozero      no relay slot zeroing at all (shows why it is needed: stale flags)
  --mut release_before_flush | no_atomic_barrier   deliberate protocol breaks (model sensitivity)
"""
import argparse
import collections
import heapq
import itertools
import random

XP, XM, YP, YM = 0, 1, 2, 3
DIRS = (XP, XM, YP, YM)
DNAME = {XP: "X+", XM: "X-", YP: "Y+", YM: "Y-"}


def is_x(d):
    return d in (XP, XM)


class Topo:
    def __init__(self, R, C, yfirst=False):
        self.R, self.C, self.N, self.yfirst = R, C, R * C, yfirst

    def coord(self, i):
        return divmod(i, self.C)

    def index(self, r, c):
        return r * self.C + c

    def first_hop(self, s, t):
        (sr, sc), (tr, tc) = self.coord(s), self.coord(t)
        dx, dy = (tc - sc) % self.C, (tr - sr) % self.R
        xd = XP if 2 * dx <= self.C else XM
        yd = YP if 2 * dy <= self.R else YM
        if not self.yfirst:
            return xd if sc != tc else yd
        return yd if sr != tr else xd

    def on_line(self, a, b, d):
        (ar, ac), (br, bc) = self.coord(a), self.coord(b)
        return ar == br if is_x(d) else ac == bc

    def hops_along(self, s, t, d):
        (sr, sc), (tr, tc) = self.coord(s), self.coord(t)
        if is_x(d):
            k = (tc - sc) % self.C if d == XP else (sc - tc) % self.C
        else:
            k = (tr - sr) % self.R if d == YP else (sr - tr) % self.R
        assert 0 < k < 256
        return k

    def ports(self, chip):
        return [d for d in DIRS if (self.C if is_x(d) else self.R) > 1]


class PortPlan:
    def __init__(self, N):
        self.route = [None] * N  # (target chip, hops, ring k | None)
        self.rings = []  # (T, d2, j)
        self.inputs = []  # source chips
        self.input_returner = []
        self.input_entry = []
        self.returns = []
        self.return_ring = []
        self.barrier = []


def relay_plan(topo):
    """combine_host.cpp relay_plan(), line for line."""
    N = topo.N
    plan = {(c, d): PortPlan(N) for c in range(N) for d in topo.ports(c)}
    for s in range(N):
        for t in range(N):
            if s == t:
                continue
            d1 = topo.first_hop(s, t)
            sp = plan[(s, d1)]
            if topo.on_line(s, t, d1):
                sp.route[t] = (t, topo.hops_along(s, t, d1), None)
                continue
            sr, sc = topo.coord(s)
            tr, tc = topo.coord(t)
            T = topo.index(sr, tc) if is_x(d1) else topo.index(tr, sc)
            assert topo.first_hop(s, T) == d1
            d2 = topo.first_hop(T, t)
            assert topo.on_line(T, t, d2) and is_x(d2) != is_x(d1)
            rp = plan[(T, d2)]
            if s not in rp.inputs:
                rp.inputs.append(s)
            ring = (T, d2, rp.inputs.index(s))
            if ring not in sp.rings:
                sp.rings.append(ring)
            sp.route[t] = (T, topo.hops_along(s, T, d1), sp.rings.index(ring))
    for (T, d2), rp in plan.items():
        for s in rp.inputs:
            dr = topo.first_hop(T, s)
            ret = plan[(T, dr)]
            assert ret.route[s][2] is None
            sp = plan[(s, topo.first_hop(s, T))]
            k = [i for i, r in enumerate(sp.rings) if r[0] == T and r[1] == d2]
            assert len(k) == 1
            rp.input_returner.append(dr)
            rp.input_entry.append(len(ret.returns))
            ret.returns.append(s)
            ret.return_ring.append(k[0])
    for (c, d), p in plan.items():
        for t in range(N):
            if (
                t != c
                and topo.first_hop(c, t) == d
                and (topo.coord(t)[0] == topo.coord(c)[0] or topo.coord(t)[1] == topo.coord(c)[1])
            ):
                p.barrier.append(t)
    return plan


class Violation(Exception):
    pass


class Slot:
    __slots__ = ("f", "kind", "payload", "call", "wid", "p0", "zeroed")

    def __init__(self):
        self.f, self.kind, self.payload, self.call, self.wid, self.p0, self.zeroed = 0, None, None, -1, None, None, -1


class Core:
    """A combine port core (chip, dir, link): its L1 words, persistent barrier / gate words."""

    def __init__(self, sim, chip, d, link, plan):
        self.sim, self.chip, self.d, self.link, self.plan = sim, chip, d, link, plan
        self.name = f"chip{chip}:{DNAME[d]}:l{link}"
        self.bar0 = self.bar1 = self.released = 0
        self.state_epoch = self.exited = self.in_call = -1
        self.slots = [Slot() for _ in range(len(plan.inputs) * sim.depth)]
        self.where = "idle"
        self.zero_misc()

    def zero_misc(self):
        N = self.sim.topo.N
        self.rcred = [0] * 8
        self.rcons = [0] * 16
        self.rfins = 0
        self.rtot = [0] * N
        self.cred = [0] * N
        self.layr = [0] * N


class Sim:
    def __init__(self, a, seed):
        self.a = a
        self.rng = random.Random(seed)
        self.topo = Topo(a.R, a.C, a.yfirst)
        self.plan = relay_plan(self.topo)
        self.depth, self.H = a.depth, a.headers
        self.t, self.q, self.seq, self.progress_t = 0.0, [], itertools.count(), 0.0
        self.cores = {}
        for (c, d), p in self.plan.items():
            for l in range(a.L):
                self.cores[(c, d, l)] = Core(self, c, d, l, p)
        self.chip_cores = collections.defaultdict(list)
        for k, core in self.cores.items():
            self.chip_cores[k[0]].append(core)
        self.gate_zeroed = collections.Counter()
        self.need = (a.R - 1) + (a.C - 1)
        self.fifo_t = {}
        self.violations = []
        self.delivered = collections.Counter()
        self.expected_rows = set()
        self.calls_done = collections.Counter()
        self.stats = collections.Counter()
        self.call_of_chip = {}
        self.first_lost = None

    # ---- event engine
    def at(self, dt, fn):
        heapq.heappush(self.q, (self.t + dt, next(self.seq), fn))

    def spawn(self, gen, dt=0.0):
        def step():
            try:
                d = next(gen)
            except StopIteration:
                return
            self.at(d, step)

        self.at(dt, step)

    def prog(self):
        self.progress_t = self.t

    def viol(self, kind, msg):
        self.violations.append((self.t, kind, msg))
        if self.a.stop_on_violation:
            raise Violation(f"{kind}: {msg}")

    def u(self, lo, hi):
        return self.rng.uniform(lo, hi)

    def dram(self):  # plan + header-cache reads after count-in (DRAM shared with the streaming experts)
        if self.rng.random() < self.a.p_slow_dram:
            return self.u(3.0, self.a.slow_dram_us)
        return 0.5 + self.rng.expovariate(1.0)

    def conn_open(self):  # a NoC read round trip to the eth core
        if self.rng.random() < self.a.p_slow_open:
            return self.u(2.0, 10.0)
        return 0.3 + self.rng.expovariate(2.0)

    def fabric(self, src, target, hops, nbytes, land):
        """One fabric packet from port core src, first leg to chip target: in order per (connection, target)."""
        lat = hops * self.u(0.45, 0.7) + nbytes / 12000.0 + self.u(0.0, 0.3)
        key = (src.chip, src.d, src.link, target)
        t = max(self.t + lat, self.fifo_t.get(key, 0.0) + 0.01)
        self.fifo_t[key] = t
        heapq.heappush(self.q, (t, next(self.seq), land))

    def noc(self, land, lo=0.05, hi=0.4):
        self.at(self.u(lo, hi), land)

    # ---- L1 landings with hazard checks
    def land_state(self, core, call, what, fn):
        def go():
            if core.exited >= call:
                self.viol("LATE_WRITE", f"{what} (call {call}) lands on {core.name} after it finished the call")
            if core.state_epoch < call:
                self.viol("EARLY_STATE_WRITE", f"{what} (call {call}) lands on {core.name} before its state is zeroed")
            fn()
            self.prog()

        return go

    def land_slot(self, core, idx, call, kind, payload, wid, last):
        def go():
            s = core.slots[idx]
            if core.exited >= call:
                self.viol("LATE_WRITE", f"relay slot {idx} (call {call}) on {core.name} after it finished")
            if not last:
                s.p0 = wid
                return
            if s.f and s.call == call:
                self.viol("SLOT_OVERWRITE", f"{core.name} slot {idx}: landed slot overwritten (call {call})")
            if s.zeroed < call:
                self.stats["slot_write_before_zeroing"] += 1
            s.f, s.kind, s.payload, s.call, s.wid = 1, kind, payload, call, wid
            self.prog()

        return go

    # ---- one chip's zero gate for a call (accumulator 0's reader)
    def gate_proc(self, chip, call):
        cores = self.chip_cores[chip]
        target = call * (len(cores) + self.a.extra_countins)
        for _ in range(self.a.extra_countins):  # accumulators / y writers zeroing their words
            self.at(self.u(0.2, self.a.extra_countin_us), lambda: self.gate_zeroed.update([chip]))
        while self.gate_zeroed[chip] < target:
            yield 0.1
        order = list(cores)
        self.rng.shuffle(order)
        for core in order:

            def rel(core=core):
                core.released += 1

            self.noc(rel, 0.05, 0.6)
            yield 0.02

    # ---- a port core's call
    def port_proc(self, core, call, rows):
        a, topo, p, H, D = self.a, self.topo, core.plan, self.H, self.depth
        N = topo.N
        core.in_call = call
        core.where = "start"
        yield self.u(0.0, a.dispatch_skew_us)
        core.zero_misc()
        core.state_epoch = call

        def zero_relay_flags():
            for idx, s in enumerate(core.slots):
                if s.f and s.call == call:
                    self.stats["lost_slot"] += 1
                    if self.first_lost is None:
                        self.first_lost = (self.t, core.name, idx, s.kind)
                    self.viol(
                        "LOST_SLOT",
                        f"{core.name} slot {idx}: a landed call-{call} {s.kind} wiped by the relay slot zeroing",
                    )
                s.f = 0
                s.zeroed = call

        if a.fix == "zero_first":
            zero_relay_flags()
        yield 0.3  # noc write_zeros barrier
        self.noc(lambda: self.gate_zeroed.update([core.chip]))  # count_in
        core.where = "dram"
        yield self.dram()
        core.where = "wait_released"
        while core.released < call:
            yield 0.1
        core.where = "conn_open"
        yield self.conn_open()
        if a.fix == "none":
            yield 0.004 * len(core.slots)  # the zero loop [396-403]
            zero_relay_flags()
        elif a.fix == "nozero":
            for s in core.slots:
                s.zeroed = call
        core.where = "barrier"
        if core.link == 0:
            for t in p.barrier:
                for tc in self.chip_cores[t]:

                    def inc(tc=tc):
                        tc.bar0 += 1

                    self.fabric(core, t, topo.hops_along(core.chip, t, core.d), 16, inc)
                    yield 0.15
        target = (core.bar1 + 1) * self.need
        while core.bar0 < target:
            yield 0.1
        core.bar1 += 1
        self.prog()

        rsent = [0] * len(p.rings)
        rhead = [0] * len(p.inputs)
        rpend = [0] * len(p.inputs)
        rret = [0] * len(p.returns)
        st = dict(unflushed=0, rpend_total=0, rfin_pend=0, rfin_taken=0, returned=0, atomics=0, reads=0)
        used = [0] * N
        rdone = [0] * N
        my_rows = list(rows)
        sent_rows = [False] * len(my_rows)
        inj_done = 0
        n_ret = self.n_ret[(core.chip, core.d, core.link, call)]
        lay_pend = set(s for s in range(N) if s != core.chip and topo.first_hop(core.chip, s) == core.d)
        fence_homes = set(lay_pend)
        lay_ready_t = self.t + self.u(0.5, 4.0)

        def room(k):
            return k is None or rsent[k] - core.rcred[k] < D

        def count_send(slot_idx=None, wid=None):
            """A send's L1 read finishes later; a relay slot's read checks the slot was not re-written meanwhile."""
            st["unflushed"] += 1
            st["reads"] += 1

            def done():
                st["reads"] -= 1
                if slot_idx is not None:
                    s = core.slots[slot_idx]
                    if s.wid != wid:
                        self.viol(
                            "SLOT_REUSED_BEFORE_READ",
                            f"{core.name} slot {slot_idx} re-written before its forward was read",
                        )

            self.at(self.u(0.05, a.read_us), done)

        def deliver_final(sender, dst, kind, inner, nbytes, pieces):
            tgt, hops, k = sender.plan.route[dst]
            assert k is None and tgt == dst, (sender.name, dst, sender.plan.route[dst])
            if kind == "row":
                rid, src_link, src_chip = inner

                def land():
                    if self.call_of_chip.get(dst, 0) < call:
                        self.viol("EARLY_ROW", f"row {rid} lands on chip {dst} before its call {call} started")
                    self.delivered[rid] += 1
                    if self.delivered[rid] > 1:
                        self.viol("DUP_ROW", f"row {rid} delivered twice")
                    self.acc_queue[(dst, call)].append((src_chip, src_link))
                    self.prog()

                for piece in range(pieces):
                    self.fabric(sender, tgt, hops, nbytes // pieces, land if piece == pieces - 1 else (lambda: None))
            elif kind == "cred":
                h, v, sport = inner

                def setc():
                    if v < sport.cred[h]:
                        self.viol("NONMONO", f"credit snapshot {h}->{sport.name} {v} < {sport.cred[h]}")
                    sport.cred[h] = v

                self.fabric(sender, tgt, hops, nbytes, self.land_state(sport, call, f"credit from {h}", setc))
            elif kind == "layout":
                h, sport = inner

                def setl():
                    sport.layr[h] = call

                self.fabric(sender, tgt, hops, nbytes, self.land_state(sport, call, f"layout from {h}", setl))
            else:
                raise AssertionError(kind)

        def send_to(dst, kind, inner, wid, nbytes, pieces=1):
            if wid is None:
                wid = ("w", next(self.seq))
            tgt, hops, k = p.route[dst]
            if k is None:
                deliver_final(core, dst, kind, inner, nbytes, pieces)
                for _ in range(pieces):
                    count_send()
                return
            T, d2, j = p.rings[k]
            rc = self.cores[(T, d2, core.link)]
            idx = j * D + rsent[k] % D
            for piece in range(pieces):
                last = piece == pieces - 1
                self.fabric(
                    core, tgt, hops, nbytes // pieces, self.land_slot(rc, idx, call, kind, (inner, dst), wid, last)
                )
                count_send()
            rsent[k] += 1
            self.stats["relayed"] += 1

        def relay_release():
            fins = 0
            if st["rpend_total"] == 0 and st["rfin_pend"] == 0:
                return 0
            for j in range(len(p.inputs)):
                if rpend[j]:
                    ret = self.cores[(core.chip, p.input_returner[j], core.link)]
                    m, n = p.input_entry[j], rpend[j]
                    st["atomics"] += 1

                    def inc(ret=ret, m=m, n=n):
                        if ret.state_epoch < call:
                            self.viol("EARLY_STATE_WRITE", f"rcons inc on {ret.name} before zeroed")
                        if ret.exited >= call:
                            self.viol("LATE_WRITE", f"rcons inc on {ret.name} after exit")
                        ret.rcons[m] += n
                        st["atomics"] -= 1
                        self.prog()

                    self.noc(inc)
                    rpend[j] = 0
            st["rpend_total"] = 0
            fins, st["rfin_pend"] = st["rfin_pend"], 0
            return fins

        def send_fins(fins):
            for j in range(len(p.inputs)):
                if fins >> j & 1:
                    ret = self.cores[(core.chip, p.input_returner[j], core.link)]
                    st["atomics"] += 1

                    def inc(ret=ret):
                        if ret.exited >= call:
                            self.viol("LATE_WRITE", f"rfins inc on {ret.name} after exit")
                        ret.rfins += 1
                        st["atomics"] -= 1
                        self.prog()

                    self.noc(inc)

        def flush():
            while st["reads"]:  # noc_async_writes_flushed
                yield 0.05
            st["unflushed"] = 0
            fins = relay_release()
            if fins:
                if a.mut != "no_atomic_barrier":
                    while st["atomics"]:  # noc_async_atomic_barrier
                        yield 0.05
                send_fins(fins)

        def relay_step():
            did = False
            for j in range(len(p.inputs)):
                idx = j * D + rhead[j] % D
                s = core.slots[idx]
                if not s.f:
                    continue
                if s.call != call:
                    self.viol(
                        "STALE_SLOT", f"{core.name} slot {idx}: a stale descriptor (call {s.call}) taken in call {call}"
                    )
                    s.f = 0
                    continue
                if s.kind == "fin":
                    st["rfin_taken"] |= 1 << j
                    st["rfin_pend"] |= 1 << j
                else:
                    pieces = 2 if s.kind == "row" else 1
                    if st["unflushed"] + pieces > H:
                        return did
                    if s.kind == "row" and s.p0 != s.wid:
                        self.viol("TORN_ROW", f"{core.name} slot {idx}: piece 0 {s.p0} != {s.wid}")
                    inner, dst = s.payload
                    deliver_final(core, dst, s.kind, inner, 10304 if s.kind == "row" else 128, pieces)
                    for _ in range(pieces):
                        count_send(idx, s.wid)
                    self.stats["forwarded"] += 1
                s.f = 0
                rhead[j] += 1
                rpend[j] += 1
                st["rpend_total"] += 1
                did = True
                if a.mut == "release_before_flush":
                    send_fins(relay_release())
            return did

        def give_back_relay(all_):
            did = False
            for m, src in enumerate(p.returns):
                v = core.rcons[m]
                if v == rret[m] or (not all_ and v - rret[m] < (D + 1) // 2):
                    continue
                if st["unflushed"] >= H:
                    return did, True
                k = p.return_ring[m]
                sp = self.cores[(src, topo.first_hop(src, core.chip), core.link)]

                def setr(sp=sp, k=k, v=v):
                    if v < sp.rcred[k]:
                        self.viol("NONMONO", f"hop credit {core.name}->{sp.name}[{k}] {v} < {sp.rcred[k]}")
                    sp.rcred[k] = v

                tgt, hops, kk = p.route[src]
                assert kk is None
                self.fabric(core, tgt, hops, 16, self.land_state(sp, call, f"hop credit k{k}", setr))
                count_send()
                rret[m] = v
                did = True
            return did, False

        def give_back(all_):
            for s in range(N):
                if s == core.chip or topo.first_hop(core.chip, s) != core.d:
                    continue
                pend = core.rtot[s] - rdone[s]
                if pend == 0 or not room(p.route[s][2]) or (not all_ and pend < a.cred_thr):
                    continue
                if st["unflushed"] >= H:
                    return True
                v = core.rtot[s]
                sport = self.cores[(s, topo.first_hop(s, core.chip), core.link)]
                send_to(s, "cred", (core.chip, v, sport), None, 128)
                st["returned"] += v - rdone[s]
                rdone[s] = v
            return False

        def send_layouts():
            if self.t < lay_ready_t:
                return False
            for s in sorted(lay_pend):
                if not room(p.route[s][2]):
                    continue
                if st["unflushed"] >= H:
                    return True
                sport = self.cores[(s, topo.first_hop(s, core.chip), core.link)]
                send_to(s, "layout", (core.chip, sport), None, 128)
                lay_pend.discard(s)
            return False

        def send_row(i):
            rid, home = my_rows[i]
            if core.layr[home] != call or not room(p.route[home][2]):
                return False
            send_to(home, "row", (rid, core.link, core.chip), rid, 10304, pieces=2)
            used[home] += 1
            return True

        def service():
            did = relay_step() if p.inputs else False
            nf = False
            if p.returns:
                d2, nf = give_back_relay(not did)
                did |= d2
            if nf or (not did and (st["unflushed"] or st["rpend_total"] or st["rfin_pend"])):
                yield from flush()

        core.where = "main"
        while inj_done < len(my_rows) or st["returned"] < n_ret or lay_pend:
            did = False
            if p.inputs and st["unflushed"] < H and relay_step():
                did = True
            if p.returns and st["unflushed"] < H:
                d2, nf = give_back_relay(False)
                did |= d2
                if nf:
                    yield from flush()
            pending = sum(core.rtot) != st["returned"]
            if pending and st["unflushed"] < H and give_back(False):
                yield from flush()
            if lay_pend and send_layouts():
                yield from flush()
            for i in range(len(my_rows)):
                if st["unflushed"] + 2 > H:
                    break
                if not sent_rows[i] and send_row(i):
                    sent_rows[i] = True
                    inj_done += 1
                    did = True
            if st["unflushed"] + 2 > H or (not did and (st["unflushed"] or st["rpend_total"] or st["rfin_pend"])):
                yield from flush()
                did = True
            if not did and pending and give_back(True):
                yield from flush()
            if not did and p.returns:
                _, nf = give_back_relay(True)
                if nf:
                    yield from flush()
            yield self.u(0.05, 0.3)
        yield from flush()
        core.where = "fin"
        for k in range(len(p.rings)):
            while not room(k):
                yield from service()
                yield 0.1
            if st["unflushed"] >= H:
                yield from flush()
            T, d2, j = p.rings[k]
            rc = self.cores[(T, d2, core.link)]
            idx = j * D + rsent[k] % D
            self.fabric(
                core,
                T,
                topo.hops_along(core.chip, T, core.d),
                32,
                self.land_slot(rc, idx, call, "fin", None, ("fin", next(self.seq)), True),
            )
            count_send()
            rsent[k] += 1
        yield from flush()
        core.where = "fin_credits"
        while any(core.rcred[k] != rsent[k] for k in range(len(p.rings))):
            yield from service()
            yield 0.1
        core.where = "drain"
        while any(core.cred[h] != used[h] for h in range(N)):
            yield from service()
            yield 0.1
        core.where = "fence"
        for h in sorted(fence_homes):
            while core.layr[h] != call:
                yield from service()
                yield 0.1
        core.where = "relay_exit"
        allin = (1 << len(p.inputs)) - 1
        while st["rfin_taken"] != allin or st["rpend_total"] or st["rfin_pend"]:
            yield from service()
            yield 0.1
        core.where = "return_exit"
        while core.rfins != len(p.returns) or any(core.rcons[m] != rret[m] for m in range(len(p.returns))):
            yield from service()
            yield 0.1
        yield from flush()
        while st["atomics"]:  # conn.close + noc_async_atomic_barrier
            yield 0.05
        core.exited = call
        core.where = "done"
        self.prog()
        self.core_done(core, call)

    def acc_proc(self, chip, call):
        """The home's accumulators: take landed rows, count them on the returning port (the row's link)."""
        q = self.acc_queue[(chip, call)]
        n = self.rows_to_home[(chip, call)]
        done = 0
        while done < n:
            if q:
                src, link = q.popleft()
                yield self.u(0.2, 1.5)
                ret = self.cores[(chip, self.topo.first_hop(chip, src), link)]

                def inc(ret=ret, src=src):
                    if ret.state_epoch < call:
                        self.viol("EARLY_STATE_WRITE", f"rtot inc on {ret.name} before zeroed")
                    ret.rtot[src] += 1
                    self.prog()

                self.noc(inc)
                done += 1
            else:
                yield 0.2

    def core_done(self, core, call):
        self.done_count[(core.chip, call)] += 1
        if self.done_count[(core.chip, call)] == len(self.chip_cores[core.chip]):
            self.calls_done[core.chip] = call
            if call < self.a.calls:
                chip = core.chip

                def nxt():  # other ops ran on this chip's L1 between the calls: stale relay slot flags
                    for c in self.chip_cores[chip]:
                        for s in c.slots:
                            if self.rng.random() < self.a.p_garbage:
                                s.f, s.kind, s.call, s.wid = 1, "row", -2, None
                    self.start_chip_call(chip, call + 1)

                self.at(self.u(5.0, self.a.between_us), nxt)

    def start_chip_call(self, chip, call):
        self.call_of_chip[chip] = call
        self.spawn(self.gate_proc(chip, call))
        self.spawn(self.acc_proc(chip, call))
        for core in self.chip_cores[chip]:
            self.spawn(self.port_proc(core, call, self.rows_of[(core.chip, core.d, core.link, call)]))

    def make_rows(self):
        topo, a, N = self.topo, self.a, self.topo.N
        self.rows_of = collections.defaultdict(list)
        self.n_ret = collections.Counter()
        self.rows_to_home = collections.Counter()
        self.acc_queue = collections.defaultdict(collections.deque)
        self.done_count = collections.Counter()
        rid = 0
        for call in range(1, a.calls + 1):
            for s in range(N):
                for _ in range(a.rows):
                    h = self.rng.randrange(N - 1)
                    h = h if h < s else h + 1
                    l = self.rng.randrange(a.L)
                    self.rows_of[(s, topo.first_hop(s, h), l, call)].append((rid, h))
                    self.n_ret[(h, topo.first_hop(h, s), l, call)] += 1
                    self.rows_to_home[(h, call)] += 1
                    self.expected_rows.add(rid)
                    rid += 1

    def run(self):
        self.make_rows()
        for chip in range(self.topo.N):
            self.start_chip_call(chip, 1)
        while self.q:
            t, _, fn = heapq.heappop(self.q)
            self.t = t
            fn()
            if self.t - self.progress_t > self.a.hang_us:
                return "HANG"
            if all(self.calls_done[c] == self.a.calls for c in range(self.topo.N)):
                break
        missing = [r for r in self.expected_rows if self.delivered[r] != 1]
        if missing:
            self.viol("MISSING_ROWS", f"{len(missing)} rows not delivered exactly once")
        return "OK" if all(self.calls_done[c] == self.a.calls for c in range(self.topo.N)) else "STUCK"

    def hang_report(self, limit=10):
        out = []
        where = collections.Counter(c.where for c in self.cores.values())
        out.append(f"  port cores by place: {dict(where)}")
        n = 0
        for core in self.cores.values():
            if core.slots and any(s.f for s in core.slots) and n < limit:
                D = self.depth
                rings = " ".join(
                    "".join(str(s.f) for s in core.slots[j * D : (j + 1) * D]) for j in range(len(core.plan.inputs))
                )
                out.append(f"  relay {core.name} (call {core.in_call}, {core.where}) sub-ring flags: {rings}")
                n += 1
        return out


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--C", type=int, default=8)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--yfirst", action="store_true")
    ap.add_argument("--depth", type=int, default=9)
    ap.add_argument("--headers", type=int, default=8)
    ap.add_argument("--rows", type=int, default=12, help="rows per chip per call")
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--fix", default="none", choices=["none", "zero_first", "nozero"])
    ap.add_argument("--mut", default="", choices=["", "release_before_flush", "no_atomic_barrier"])
    ap.add_argument("--p-slow-dram", type=float, default=0.02)
    ap.add_argument("--slow-dram-us", type=float, default=30.0)
    ap.add_argument("--p-slow-open", type=float, default=0.01)
    ap.add_argument("--dispatch-skew-us", type=float, default=2.0)
    ap.add_argument("--extra-countins", type=int, default=2)
    ap.add_argument("--extra-countin-us", type=float, default=3.0)
    ap.add_argument("--read-us", type=float, default=1.0)
    ap.add_argument("--cred-thr", type=int, default=4)
    ap.add_argument("--between-us", type=float, default=40.0)
    ap.add_argument("--p-garbage", type=float, default=0.3)
    ap.add_argument("--hang-us", type=float, default=2000.0)
    ap.add_argument("--stop-on-violation", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    return ap


def campaign(a):
    """Runs a.seeds seeds; returns (results Counter, violation kinds Counter, stats Counter, hangs with a lost slot)."""
    res, kinds, st = collections.Counter(), collections.Counter(), collections.Counter()
    hang_with_lost = hang_total = 0
    for seed in range(a.seed0, a.seed0 + a.seeds):
        sim = Sim(a, seed)
        try:
            r = sim.run()
        except Violation as e:
            r = "VIOLATION"
            if a.verbose:
                print(f"seed {seed}: {e}")
        res[r] += 1
        st.update(sim.stats)
        for _, k, _ in sim.violations:
            kinds[k] += 1
        if r == "HANG":
            hang_total += 1
            hang_with_lost += sim.stats["lost_slot"] > 0
        if a.verbose and (r != "OK" or sim.violations):
            print(
                f"seed {seed}: {r} t={sim.t:.1f}us violations {dict(collections.Counter(k for _, k, _ in sim.violations))} first_lost {sim.first_lost}"
            )
            for v in sim.violations[:4]:
                print(f"   {v[0]:.2f}us {v[1]} {v[2]}")
            if r == "HANG":
                for line in sim.hang_report():
                    print(line)
    return res, kinds, st, hang_with_lost, hang_total


def config(**kw):
    """argparse defaults with overrides, e.g. config(fix="zero_first", depth=4, seeds=3)."""
    a = parser().parse_args([])
    for k, v in kw.items():
        assert hasattr(a, k), k
        setattr(a, k, v)
    return a


def main():
    a = parser().parse_args()
    res, kinds, st, hang_with_lost, hang_total = campaign(a)
    print(
        f"R{a.R}xC{a.C} L{a.L} depth {a.depth} fix={a.fix} mut={a.mut or '-'} p_slow_dram={a.p_slow_dram} "
        f"seeds {a.seeds} x calls {a.calls}: {dict(res)} | violations {dict(kinds)} | hangs with a lost slot "
        f"{hang_with_lost}/{hang_total} | slot writes before zeroing {st['slot_write_before_zeroing']} "
        f"relayed {st['relayed']} forwarded {st['forwarded']}"
    )


if __name__ == "__main__":
    main()
