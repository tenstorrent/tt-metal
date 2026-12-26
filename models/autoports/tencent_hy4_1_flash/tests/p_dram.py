"""The DRAM state that prefill and decode share, on the host, no boards: every write and read of the attentions' tensors, with the page
formulas and masks of the kernels (copied by hand from p_k_*, p_d1_b, p_d2_a, p_d2_m, p_d3_*, k_a, d_a, d_b, d_dm.h; decode for 16 users
writes and reads the same pages per user), through chunks and decode steps in any order, several slots and layers. Checked:
  values   a read whose bytes are used finds what the last pass over that token or group wrote (each piece holds the number of that pass)
  order    two accesses of one program to the same piece, one a write, must lie in different phases; a phase ends with a wait that the
           comment at the phase names. Between programs: the writer's kernel ends behind a write barrier (checked in the source text) and
           the next program starts when all cores have ended; writes of the host are in the same command queue
  places   no page behind a tensor's end, no page written twice in a program
A slot may go back by at most 512 positions from the highest one written since it began at 0, unless its ring is restored: the cases keep to it.
Not checked: the choice itself (every earlier group may be chosen), values inside L1 (p_l1.py), and whether a count can arrive before data.
  python -m ...tests.p_dram [rounds]"""
import collections, os, re, sys

import numpy as np

NONE = -1
BLOCKS, SLOTS, SUBS, SWAS = 80, 3, (0, 11), (0, 29)  # pool blocks; slots; sparse and sliding layers looked at, the first and the last
KERNELS = os.path.join(os.path.dirname(__file__), "..", "tt", "kernels")


class Mem:
    """pages x pieces x words"""

    def __init__(self, name, pages, pieces, words=1):
        self.name, self.v = name, np.full((pages, pieces, words), NONE, np.int64)


class World:
    def __init__(self, fault=None):
        n = 12
        self.fault, self.turn, self.found, self.pairs = fault, 0, collections.OrderedDict(), collections.Counter()
        self.lat, _, self.part = Mem("latents", 4 * n * BLOCKS * 16, 4), None, Mem("token keys", n * 16, 4)
        self.ring = Mem("ring", 30 * SLOTS * 32, 32)
        self.own = {}  # tensors of a chunk size
        self.table = np.zeros((SLOTS, 4096), int)
        free = np.random.default_rng(1).permutation(np.arange(1, BLOCKS))
        for s in range(SLOTS):  # shuffled blocks, block 0 is never used
            self.table[s, : (BLOCKS - 1) // SLOTS] = free[s :: SLOTS][: (BLOCKS - 1) // SLOTS]
        self.reach = (BLOCKS - 1) // SLOTS * 256
        self.truth = np.full((SLOTS, self.reach), NONE, np.int64)
        self.writer, self.log, self.prog = {}, [], None

    def bad(self, text):
        self.found.setdefault(f"{self.prog}: {text}", self.when)

    def begin(self, prog):
        self.prog, self.log = prog, []

    def write(self, m, phase, page, piece, value):
        page, piece = np.broadcast_arrays(np.asarray(page), np.asarray(piece))
        if page.size == 0:
            return
        if page.min() < 0 or page.max() >= len(m.v):
            return self.bad(f"writes behind the end of {m.name}")
        f = page.reshape(-1) * m.v.shape[1] + piece.reshape(-1)
        if len(np.unique(f)) < len(f):
            self.bad(f"writes a piece of {m.name} twice in one go")
        self._order(m, "W", phase, f)
        m.v[page, piece] = value
        self.writer.setdefault(m.name, np.full(m.v.shape[0] * m.v.shape[1], -1))[f] = self._id()

    def _id(self):
        self.ids = getattr(self, "ids", [])
        if self.prog not in self.ids:
            self.ids.append(self.prog)
        return self.ids.index(self.prog)

    def _order(self, m, kind, phase, f):
        for k, mm, ph, g in self.log:
            if mm is m and (k == "W" or kind == "W") and ph == phase and len(np.intersect1d(f, g)):
                self.bad(f"{k} and {kind} of the same piece of {m.name} in phase {phase}")
        self.log.append((kind, m, phase, f))

    def read(self, m, phase, page, piece, want, used=True):
        """used False: read, but the kernel masks it"""
        page, piece = np.broadcast_arrays(np.asarray(page), np.asarray(piece))
        if page.size == 0:
            return
        if page.min() < 0 or page.max() >= len(m.v):
            return self.bad(f"reads behind the end of {m.name}")
        if not used:
            return
        f = page.reshape(-1) * m.v.shape[1] + piece.reshape(-1)
        self._order(m, "R", phase, f)
        got, want = m.v[page, piece], np.broadcast_to(np.asarray(want), m.v[page, piece].shape)
        w = self.writer.get(m.name)
        for i in np.unique(w[f]) if w is not None else []:
            self.pairs[m.name, self.ids[i] if i >= 0 else "nobody", self.prog] += 1
        ne = (got != want).any(-1) | (want == NONE).any(-1)
        if ne.any():
            i = tuple(np.argwhere(ne)[0])
            self.bad(f"{m.name}: page {page[i]} piece {piece[i]} holds {got[i].tolist()}, needed {want[i].tolist()} ({int(ne.sum())} pieces)")

    # ---- addresses
    def pool(self, slot, g):
        """group g -> its latent page within a layer; the pages of chip g % 4 come behind those of the chips before it"""
        return (g & 3) * 12 * BLOCKS * 16 + self.table[slot, g >> 6] * 16 + (g >> 2 & 15)

    # ---- a chunk
    def chunk(self, slot, start, end, T):
        self.turn += 1
        n, R = self.turn, T // 32
        self.when = f"slot {slot}, chunk {start} to {end} of {T}, pass {n}"
        self.truth[slot, start:end] = n
        self.truth[slot, end:] = NONE
        if T not in self.own:
            z = lambda name, p, q=1: Mem(f"{name}", p, q)
            self.own[T] = dict(qa=z("q_a", R * 32), hw=z("head weights", R), gate=z("gates", R * 64), sel=z("lists", T), kqa=z("swa q_a", R), klat=z("swa latents", R + 16, 32), kkr=z("swa keys", R + 16, 32), kg=z("swa gates", R * 16), kout=z("swa values", R * 8))
        for i in range(2):
            self.swa(slot, start, end, T, SWAS[i], n * 100 + SWAS[i])
            self.dsa(slot, start, end, T, SUBS[i], n * 100 + 50 + SUBS[i])

    def swa(self, slot, start, end, T, layer, tag):
        """phases: 0 up to barrier 1 (norms and prior rows are in DRAM), 1 up to barrier 2 (gates), 2 up to barrier 3 (the first of two
        passes has written its values), 3 behind it; 4 behind L_A, when this core reads nothing more, and behind the last pass"""
        self.begin("sliding window")
        t, R, P, first = self.own[T], T // 32, min(16, start // 32), (layer * SLOTS + slot) * 32
        tr = lambda pos: np.where(pos < end, self.truth[slot, np.minimum(pos, self.reach - 1)], -2)  # -2: a row behind the end, normed to 0
        rows, q = np.arange(R)[:, None], np.arange(32)[None]
        old = np.arange(P)[:, None]
        pos = (start // 32 - P + old) * 32 + q
        self.read(self.ring, 0, first + ((start // 32 - P + old) & 31), q, self.truth[slot, pos][..., None])
        self.write(t["kqa"], 0, np.arange(R), 0, tag)
        for m in (t["klat"], t["kkr"]):
            self.write(m, 0, rows + P, q, tr(start + rows * 32 + q)[..., None])
            self.write(m, 0, old, q, self.truth[slot, pos][..., None])
        self.read(t["kqa"], 1, np.arange(R), 0, tag)
        self.write(t["kg"], 1, np.arange(R * 16), 0, tag)
        for ph, m in ((1, t["klat"]), (2, t["kkr"])):
            self.read(m, ph, old, q, self.truth[slot, pos][..., None])
            self.read(m, ph, rows + P, q, tr(start + rows * 32 + q)[..., None])
        self.read(t["kg"], 2, np.arange(R * 16), 0, tag)
        if R > 32:
            self.write(t["kout"], 2, np.arange(R * 8), 0, tag)
            self.read(t["kout"], 3, np.arange(R * 8), 0, tag)
        # the ring: cores 0 .. 31 a row each, core 32 the rest of the page that the cut last row shares with an older one
        ln = end - start
        nr, cut = (ln + 31) // 32, ln & 31
        oldest = max(nr - 32, 0)
        for u in range(33):
            r = oldest + u if u < 32 else oldest - 1 if cut and nr > 32 else -1
            if r >= nr or r < 0:
                continue
            lo, hi = cut if u == 32 else 0, cut if cut and r == nr - 1 else 32
            if self.fault == "cut":
                hi = 32
            y = np.arange(lo, hi)
            v = tr(start + r * 32 + y)[:, None]
            self.read(t["klat"], 4, P + r, y, v)
            self.write(self.ring, 4, first + ((start // 32 + r) & 31), y, v)

    def dsa(self, slot, start, end, T, sub, tag):
        t, R, B0 = self.own[T], T // 32, sub * BLOCKS
        truth = self.truth[slot]
        four = lambda g: truth[g[..., None] * 4 + np.arange(4)]
        self.begin("keys and state")  # one phase: nothing that it writes is read by it
        g = np.arange(start // 4, (end + 3) // 4)
        q = np.arange(4)
        self.write(self.lat, 0, (B0 * 16 + self.pool(slot, g))[:, None], q[None], np.where(g[:, None] * 4 + q < end, truth[np.minimum(g[:, None] * 4 + q, self.reach - 1)], -2)[..., None])
        self.write(t["hw"], 0, np.arange(R), 0, tag)
        for chip in range(4):  # a key page of the chip: groups 4 k + chip of the block; what is not complete is 0
            for b in range(R // 8 + (R % 8 > 0)):
                if start + b * 256 < end:
                    k = np.arange(16)
                    gg = start // 4 + b * 64 + k * 4 + chip
                    full = (gg * 4 + 4 <= end) & (k < min(8, R - b * 8) * 2)
                    v = np.where(full[:, None], four(np.minimum(gg, self.reach // 4 - 1)), -3)
                    self.keyw(chip, 0, sub, self.table[slot, (start >> 8) + b], k, v)
        if end & 3 and self.fault != "part":
            self.write(self.part, 0, sub * 16 + slot, q, np.where((end & ~3) + q < end, truth[(end & ~3) + q], -2)[:, None])
        self.write(t["qa"], 0, np.arange(R * 32), 0, tag)
        self.write(t["gate"], 0, np.arange(R * 64), 0, tag)
        for row0 in range(0, R, 16):
            Rp = min(R, 16)
            rows = [r for r in range(row0, min(row0 + Rp, R)) if start + r * 32 < end]
            self.begin("scores")
            blocks = (end + 255) >> 8
            for r in rows:
                last = start + r * 32 + 31
                if last // 4 <= 511:
                    continue
                self.read(t["hw"], 0, r, 0, tag)
                self.read(t["qa"], 0, r * 32 + np.arange(32), 0, tag)
                own = (min(end - 1, last)) // 4  # of the row's last token that chooses
                for chip in range(4):
                    k = np.arange((own + 3 - chip) >> 2)
                    if len(k) and k[-1] >> 4 >= blocks:
                        self.bad("scores of a key page that was not read count")
                    self.keyr(chip, 0, sub, self.table[slot, k >> 4], k & 15, four(k * 4 + chip))
            self.begin("choice")
            for r in rows:
                qq = np.arange(min(32, end - start - r * 32))
                self.write(t["sel"], 0, r * 32 + qq, 0, tag * 10000 + r * 32 + qq[:, None])
            self.begin("sparse attention")
            for r in range(row0, min(row0 + Rp, R)):
                nq = max(0, min(32, end - start - r * 32))
                self.read(t["qa"], 0, r * 32 + np.arange(32), 0, tag)
                if not nq:
                    continue
                qq = np.arange(nq)
                self.read(t["sel"], 0, r * 32 + qq, 0, tag * 10000 + r * 32 + qq[:, None])
                p = np.arange(start + r * 32 + nq)  # all tokens up to the row's last: groups chosen, and the own ones up to the token
                self.read(self.lat, 0, B0 * 16 + self.pool(slot, p >> 2), p & 3, truth[p][:, None])
            self.begin("sum of parts")
            self.read(t["gate"], 0, np.arange(row0 * 64, min(row0 + Rp, R) * 64), 0, tag)

    # keys of the four chips lie on their own chips: a tensor each
    def keyw(self, chip, phase, sub, block, k, v):
        self.write(self._k(chip), phase, sub * -(-BLOCKS // 8) * 8 + block, k, v)

    def keyr(self, chip, phase, sub, block, k, want):
        self.read(self._k(chip), phase, sub * -(-BLOCKS // 8) * 8 + block, k, want)

    def _k(self, chip):
        ks = self.__dict__.setdefault("ks", [Mem("keys", 12 * (-(-BLOCKS // 8) * 8), 16, 4) for _ in range(4)])
        ks[chip].name = f"keys of chip {chip}"
        return ks[chip]

    # ---- decode steps: one program for one user or for several, each in its own slot
    def step(self, users):
        self.turn += 1
        n = self.turn
        self.when = f"decode step of (slot, position) {users}, pass {n}"
        for slot, p in users:
            self.truth[slot, p] = n
            self.truth[slot, p + 1 :] = NONE
        self.begin("decode, 16 users" if len(users) > 1 else "decode, one user")
        for slot, p in users:
            tr, r = self.truth[slot], p & 31
            for layer in SWAS:  # phase 0: the window; 1: behind its read barrier the new row
                first = (layer * SLOTS + slot) * 32
                w = np.arange(max(0, p - 511), p)
                self.read(self.ring, 0, first + ((w >> 5) & 31), w & 31, tr[w][:, None])
                self.write(self.ring, 1, first + ((p >> 5) & 31), r, n)
            for sub in SUBS:
                own, B0 = p >> 2, sub * BLOCKS * 16
                w = np.arange(p)  # the token's own row comes from L1 (own_row), whatever the read of its group brings
                self.read(self.lat, 0, B0 + self.pool(slot, w >> 2), w & 3, tr[w][:, None])
                self.write(self.lat, 0, B0 + self.pool(slot, own), p & 3, n)
                if own > 511:
                    for chip in range(4):
                        k = np.arange((own + 3 - chip) >> 2)
                        self.keyr(chip, 0, sub, self.table[slot, k >> 4], k & 15, tr[(k * 4 + chip)[:, None] * 4 + np.arange(4)])
                self.write(self.part, 0, sub * 16 + slot, p & 3, n)
                if p & 3 == 3:  # phase 0 as well: three other rows than the one just written
                    q = np.arange(3)
                    self.read(self.part, 0, sub * 16 + slot, q, tr[p - 3 + q][:, None])
                    v = np.r_[self.part.v[sub * 16 + slot, q, 0], n]
                    self.keyw(own & 3, 0, sub, self.table[slot, own >> 6], own >> 2 & 15, v)


def barriers():
    """kernels that write DRAM: a write or full barrier behind the last such write"""
    out = []
    dram = r"noc_async_write[a-z_]*\([^;]*(page\(|dram|part \+|, a \+ i|page_at)"
    for f in ("p_k_b.cpp", "p_d1_b.cpp", "p_d2_m.cpp", "k_a.cpp", "d_b.hpp", "u_k_a.cpp"):
        t = re.sub(r"//.*", "", open(os.path.join(KERNELS, f)).read())
        w, b = [m.end() for m in re.finditer(dram, t)], [m.end() for m in re.finditer(r"noc_async_(write|full)_barrier\(", t)]
        assert w, f
        if not b or b[-1] < w[-1]:
            out.append(f"{f}: no barrier behind the last write to DRAM")
    return out


def cases(w, rounds, seed=0):
    # what failed on the boards, and its neighbours
    for end in (2459, 3149, 2048, 2049, 2051, 2060, 2304, 2305):
        w.chunk(0, 0, 2048, 2048)
        if end > 2048:
            w.chunk(0, 2048, end, 512 if end <= 2560 else 2048)
        for p in range(end, end + 9):
            w.step([(0, p)])
    rng, size, top = np.random.default_rng(seed), [0] * SLOTS, [0] * SLOTS
    for _ in range(rounds):
        s = int(rng.integers(SLOTS))
        if rng.random() < 0.6:
            T = int(rng.choice([128, 512, 2048]))
            # a chunk begins at the last multiple of 256, at 0, or up to 512 positions behind the highest that the ring has had since: else it has lost the window
            at = min(size[s] // 256 - int(rng.integers(3)), (w.reach - T) // 256 - 1) * 256
            at = at if at > 0 and max(top[s], size[s]) - at <= 512 and rng.random() < 0.8 else 0
            size[s] = at + (T if rng.random() < 0.4 else int(rng.integers(1, T + 1)))
            top[s] = max(top[s], size[s]) if at else size[s]
            w.chunk(s, at, size[s], T)
        many = rng.random() < 0.5
        for _ in range(int(rng.integers(1, 12))):
            us = [(u, size[u]) for u in (range(SLOTS) if many else [s]) if size[u] < w.reach - 1]
            if us:
                w.step(us)
            for u, _ in us:
                size[u] += 1
                top[u] = max(top[u], size[u])


def main():
    rounds = next((int(a) for a in sys.argv[1:] if a.isdigit()), 150)
    bad = barriers()
    for x in bad:
        print("RES", x)
    w = World()
    cases(w, rounds)
    print(f"RES {w.turn} chunks and steps, {len(w.found)} findings")
    for t, at in w.found.items():
        print("RES   ", t, "|", at)
    print("RES who reads what of whom:")
    for (m, a, b), n in sorted(w.pairs.items()):
        if not m.startswith("keys of chip") or m.endswith("0"):
            print(f"RES    {m}: {a} -> {b} ({n})")
    for f in ("cut", "part"):  # the check must see these
        v = World(f)
        cases(v, 60)
        print(f"RES planted fault '{f}': {len(v.found)} findings" + (f", first: {next(iter(v.found.items()))}" if v.found else ""))
        bad += [] if v.found else [f]
    print("RES", "FAIL" if bad or w.found else "PASS")
    sys.exit(bool(bad or w.found))


if __name__ == "__main__":
    main()
