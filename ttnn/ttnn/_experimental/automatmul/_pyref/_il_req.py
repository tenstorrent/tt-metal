# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""IBW round 11 (DESIGN.md 2.33, §4 IBW-1 rounds 9-11): the 1D in-place interleaved read as a request-level discrete
model, the planner's refinement of 1D il candidates (_mode1d._il_req_refine). The C++ twin is device/model/il_req.hpp
(same arithmetic, same order: parity).

Requests (one flit each) on NoC0, X then Y. Per router: input ports X (from x - 1), Y (from y - 1), NIU; per port two VC
buffers (the request VC and its dateline twin) of `buf` requests, the NIU one queue of NIU_Q. Each cycle an input port
offers one VC whose head can leave (round robin), each output grants one input (round robin in RTL port order NIU, Y,
X: the BH crossbar's flit-level round robin; confirmed against equal-per-reader merges by the row probe, exabox
270148); a hop takes HOP cycles (the step) and its downstream slot is reserved when the flit leaves; the dateline twin
from the link out of a ring's node 0 until the turn. Doors (EP_NOC0): a read is accepted while the door holds fewer
than `door_rd` reads and held until its response's tail has left the door's NIU; the channel streams a read in w_tb /
door rate from accept + DOOR_LAT (= rt - 29 HOP - DELIVER: a request and its response cross one x ring and one y ring);
responses are (w_tb / 64 + 1)-flit packets on the response links (cut-through: a link carries one packet at a time, the
head moves a hop per HOP); the door's NIU sends one at a time. Readers: request j of a block issued at start + iss0 +
iss (j + 1) into the NIU queue (stalls while full); the block lands with its last response; the next starts on that and
on the coupled loop's gate. A class (row, side, launch phase) lands with its readers' last; a class without readers
with its (row, side)."""
import collections
import math

GX, GY = 17, 12
NN = GX * GY
EPX = (0, 0, 0, 0, 9, 9, 9, 9)
EPY = (11, 2, 9, 5, 11, 3, 8, 6)
HOP, NIU_Q, DELIVER = 9, 20, 14
_ORD = (2, 1, 0)  # output arbitration order: NIU, Y, X


class _Buf:
    __slots__ = ("q", "cap", "resv")

    def __init__(self, cap):
        self.q = collections.deque()
        self.cap = cap
        self.resv = 0

    def room(self):
        return self.cap - len(self.q) - self.resv


class Sim:
    """readers: (phys x, phys y, n0, ncols); keys / ph: _il_groups' classes (row, side) x nph, consecutive.
    gate_fn(g, k) -> earliest start of class g's block k (None: not known yet); abort_fn(t) -> True: abandon (called at
    block landings with the current time, cycles). land[g][k]: cycles (None until known)."""

    def __init__(self, readers, keys, ph, Kt, Nt, ibw, w_tb, f, door_gbps, rt, iss0, iss, door_rd, buf, nph):
        self.door_rd, self.iss0, self.iss = door_rd, iss0, iss
        self.Nt, self.ibw, self.nb = Nt, ibw, Kt // ibw
        self.NR, self.G, self.NPH = len(readers), len(keys), nph
        base, cnt = {}, collections.defaultdict(int)
        for i, k in enumerate(keys):
            if k not in base:
                base[k] = i
        self.members = [[] for _ in range(self.G)]
        self.rowside = [[] for _ in range(self.G)]
        self.rg, self.rx, self.ry, self.rn0, self.rnc, self.nper, self.t_next = [], [], [], [], [], [], []
        for i, r in enumerate(readers):
            px, py = r[0], r[1]
            k = (py, 1 if px > 9 else 0)
            p = cnt[k] % nph
            cnt[k] += 1
            g = base[k] + p
            self.rg.append(g)
            self.rx.append(px)
            self.ry.append(py)
            self.rn0.append(r[2])
            self.rnc.append(r[3])
            self.nper.append(ibw * r[3])
            self.t_next.append(ph[g])
            self.members[g].append(i)
            self.rowside[g - (g % nph)].append(i)
        self.B = [[[_Buf(buf), _Buf(buf)], [_Buf(buf), _Buf(buf)], [_Buf(NIU_Q), _Buf(0)]] for _ in range(NN)]
        self.rr_vc = [[0, 0, 0] for _ in range(NN)]
        self.rr_out = [[0, 0, 0] for _ in range(NN)]
        self.link_free = [0.0] * (NN * 2)
        self.dq = [collections.deque() for _ in range(8)]
        self.inact = [False] * NN
        self.active = []
        self.arr = []
        self.door_node = [EPY[b] * GX + EPX[b] for b in range(8)]
        self.FL = w_tb // 64 + 1
        self.door_cyc = w_tb / (door_gbps / f)
        self.DOOR_LAT = rt - 29.0 * HOP - DELIVER
        NR = self.NR
        self.rpath = [None] * (8 * NR)
        for b in range(8):
            for i in range(NR):
                pth = []
                x, y = EPX[b], EPY[b]
                while x != self.rx[i]:
                    pth.append((y * GX + x) * 2)
                    x = (x + 1) % GX
                while y != self.ry[i]:
                    pth.append((y * GX + x) * 2 + 1)
                    y = (y + 1) % GY
                self.rpath[b * NR + i] = pth
        self.blk = [0] * NR
        self.jj = [0] * NR
        self.landed = [0] * NR
        self.need = [0] * NR
        self.in_blk = [False] * NR
        self.waitg = [False] * NR
        self.rland = [[None] * self.nb for _ in range(NR)]
        self.land = [[None] * self.nb for _ in range(self.G)]
        self.gate_c = [dict() for _ in range(self.G)]
        self.qb, self.qr, self.qk, self.qx, self.qy, self.qd, self.ql = [], [], [], [], [], [], []
        self.dslots = [0] * 8
        self.ch_free = [0.0] * 8
        self.niu_free = [0.0] * 8
        self.evb = {}
        self.evn = 0
        self.unacc = [0] * 8
        self.link_rem = [0] * (NN * 2)
        for i in range(NR):
            for k in range(self.nb):
                for j in range(self.nper[i]):
                    b = self._bank_of(i, k, j)
                    self.unacc[b] += 1
                    for l in self.rpath[b * NR + i]:
                        self.link_rem[l] += 1
        self.gate_fn = None
        self.abort_fn = None
        self.aborted = False

    def read_bound(self, t):
        """a hard lower bound (cycles) on the last response's arrival: no read leaves its channel faster than one per
        channel read time, no response packet crosses a link faster than FL cycles"""
        lb = t
        for b in range(8):
            if self.unacc[b] > 0:
                lb = max(lb, max(t, self.ch_free[b]) + float(self.unacc[b]) * self.door_cyc)
        FL, lf = self.FL, self.link_free
        for l, n in enumerate(self.link_rem):
            if n > 0:
                lb = max(lb, max(t, lf[l]) + float(n) * FL)
        return lb

    def issued(self):
        return len(self.qb)

    def _bank_of(self, i, b, j):
        h, w = divmod(j, self.rnc[i])
        return ((b * self.ibw + h) * self.Nt + self.rn0[i] + w) % 8

    def _touch(self, n):
        if not self.inact[n]:
            self.inact[n] = True
            self.active.append(n)

    def _ev_push(self, te, rid, h):
        s = int(math.floor(te / HOP))
        if s < 0:
            s = 0
        self.evn += 1
        self.evb.setdefault(s, []).append((te, self.evn, rid, h))

    def _group_land(self, g, k):
        mem = self.members[g] if self.members[g] else self.rowside[g - (g % self.NPH)]
        v = -1.0
        for i in mem:
            x = self.rland[i][k]
            if x is None:
                return None
            v = x if x > v else v
        return v

    def _gate(self, i, k):
        g = self.rg[i]
        gc = self.gate_c[g]
        if k in gc:
            return gc[k]
        c = self.gate_fn(g, k) if self.gate_fn is not None else 0.0
        if c is not None:
            gc[k] = c
        return c

    def run(self):
        """-> True when every block has landed; False: abandoned (abort_fn) or no progress"""
        NR, nb, NPH, FL = self.NR, self.nb, self.NPH, self.FL
        B, rpath, link_free, link_rem = self.B, self.rpath, self.link_free, self.link_rem
        qb, qr, qk = self.qb, self.qr, self.qk
        rland, land = self.rland, self.land
        left = NR
        step = 0
        while left > 0:
            t = float(step * HOP)
            t1 = t + HOP
            for n, p, v, rid in self.arr:
                bb = B[n][p][v]
                bb.resv -= 1
                bb.q.append(rid)
                self._touch(n)
            self.arr = []
            newland = []
            cur = self.evb.pop(step, None)
            if cur:
                cur.sort(key=lambda e: (e[0], e[1]))
                for te, _, rid, h in cur:
                    b = qb[rid]
                    i = qr[rid]
                    pth = rpath[b * NR + i]
                    if h == len(pth):
                        self.landed[i] += 1
                        if self.landed[i] == self.need[i]:
                            k = qk[rid]
                            rland[i][k] = float(math.ceil(te + FL + DELIVER))
                            newland.append((i, k))
                        continue
                    l = pth[h]
                    st = te if te > link_free[l] else link_free[l]
                    if h == 0 and self.niu_free[b] > st:
                        st = self.niu_free[b]
                    link_free[l] = st + FL
                    link_rem[l] -= 1
                    if h == 0:
                        self.niu_free[b] = st + FL
                        self.dq[b].append((st + FL, rid))
                    self._ev_push(st + HOP, rid, h + 1)
            for b in range(8):
                q = self.dq[b]
                while q and q[0][0] < t1:
                    q.popleft()
                    self.dslots[b] -= 1
                    self._touch(self.door_node[b])
            for i, k in newland:
                self.in_blk[i] = False
                self.blk[i] = k + 1
                self.landed[i] = 0
                if self.blk[i] >= nb:
                    left -= 1
                else:
                    self.t_next[i] = rland[i][k]
                    self.waitg[i] = True
                g = self.rg[i]
                gs = [g]
                for p in range(NPH):
                    gg = g - (g % NPH) + p
                    if not self.members[gg]:
                        gs.append(gg)
                for gg in gs:
                    if land[gg][k] is None:
                        v = self._group_land(gg, k)
                        if v is not None:
                            land[gg][k] = v
            if newland and self.abort_fn is not None and self.abort_fn(t):
                self.aborted = True
                return False
            for i in range(NR):
                if self.blk[i] >= nb:
                    continue
                if not self.in_blk[i]:
                    if self.waitg[i] or self.blk[i] == 0:
                        c = self._gate(i, self.blk[i])
                        if c is None:
                            continue
                        if c > self.t_next[i]:
                            self.t_next[i] = c
                        self.waitg[i] = False
                    if self.t_next[i] >= t1:
                        continue
                    self.in_blk[i] = True
                    self.jj[i] = 0
                    self.landed[i] = 0
                    self.need[i] = self.nper[i]
                    self.t_next[i] = max(self.t_next[i], t) + self.iss0 + self.iss
                n = self.ry[i] * GX + self.rx[i]
                nbuf = B[n][2][0]
                while self.jj[i] < self.nper[i] and self.t_next[i] < t1 and nbuf.room() > 0:
                    b = self._bank_of(i, self.blk[i], self.jj[i])
                    self.jj[i] += 1
                    qb.append(b)
                    qr.append(i)
                    qk.append(self.blk[i])
                    self.qx.append(self.rx[i])
                    self.qy.append(self.ry[i])
                    self.qd.append(2)
                    self.ql.append(0)
                    nbuf.q.append(len(qb) - 1)
                    self._touch(n)
                    self.t_next[i] += self.iss
                if self.jj[i] >= self.nper[i]:
                    self.t_next[i] = 1e30
            self._route(t)
            step += 1
            if step > 40000000:
                return False
        for g in range(self.G):
            for k in range(nb):
                if land[g][k] is None:
                    v = self._group_land(g, k)
                    land[g][k] = v if v is not None else 0.0
        return True

    def _route(self, t):
        act2 = self.active
        self.active = []
        for n in act2:
            self.inact[n] = False
        B, qb, qd, ql, qx, qy = self.B, self.qb, self.qd, self.ql, self.qx, self.qy
        for n in act2:
            Bn = B[n]
            x, y = n % GX, n // GX
            sent = [0, 0, 0]
            movedany = False
            rvc, rout = self.rr_vc[n], self.rr_out[n]
            for cyc in range(HOP):
                offer_vc = [-1, -1, -1]
                offer_out = [-1, -1, -1]
                for p in range(3):
                    nv = 1 if p == 2 else 2
                    for k in range(1, nv + 1):
                        v = (rvc[p] + k) % nv
                        bb = Bn[p][v]
                        if not bb.q:
                            continue
                        rid = bb.q[0]
                        b = qb[rid]
                        o = 0 if x != EPX[b] else (1 if y != EPY[b] else 2)
                        if sent[o] >= HOP:
                            continue
                        if o == 2:
                            if self.dslots[b] >= self.door_rd:
                                continue
                        else:
                            dline = (1 if x == 0 else 0) if o == 0 else (1 if y == 0 else 0)
                            d = (ql[rid] if o == qd[rid] else 0) | dline
                            nn = y * GX + (x + 1) % GX if o == 0 else ((y + 1) % GY) * GX + x
                            if B[nn][o][d].room() <= 0:
                                continue
                        offer_vc[p] = v
                        offer_out[p] = o
                        break
                moved = False
                for o in range(3):
                    for k in (1, 2, 3):
                        p = _ORD[(rout[o] + k) % 3]
                        if offer_out[p] != o:
                            continue
                        bb = Bn[p][offer_vc[p]]
                        rid = bb.q.popleft()
                        if p == 0:
                            self._touch(y * GX + (x - 1 + GX) % GX)
                        elif p == 1:
                            self._touch(((y - 1 + GY) % GY) * GX + x)
                        rvc[p] = offer_vc[p]
                        rout[o] = (rout[o] + k) % 3
                        sent[o] += 1
                        moved = True
                        if o == 2:
                            b = qb[rid]
                            self.dslots[b] += 1
                            self.unacc[b] -= 1
                            cr = max(t + cyc + self.DOOR_LAT, self.ch_free[b])
                            self.ch_free[b] = cr + self.door_cyc
                            self._ev_push(cr, rid, 0)
                        else:
                            dline = (1 if x == 0 else 0) if o == 0 else (1 if y == 0 else 0)
                            d = (ql[rid] if o == qd[rid] else 0) | dline
                            qd[rid] = o
                            ql[rid] = d
                            if o == 0:
                                qx[rid] = (x + 1) % GX
                            else:
                                qy[rid] = (y + 1) % GY
                            nn = qy[rid] * GX + qx[rid]
                            B[nn][o][d].resv += 1
                            self.arr.append((nn, o, d, rid))
                        break
                if not moved:
                    break
                movedany = True
            if movedany and (Bn[0][0].q or Bn[0][1].q or Bn[1][0].q or Bn[1][1].q or Bn[2][0].q):
                self._touch(n)
