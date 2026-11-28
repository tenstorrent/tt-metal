"""late_member_light_units: bank-class run assignment variants for the R1b-bank walk (host-only).

The real descriptor's bank_layout ("row" placement, "p" ranking) deals each class's units to its members in
`_even_runs` order (the longer runs first) sorted by near_key = NoC0 RESPONSE torus hops from the bank home. The
response-nearest members are the request-FARTHEST ones (NoC0 requests go +x around the row ring to the bank's DRAM
column, just west of the home), and they get their B last. These variants keep the real layout's MEMBER SET per class
(and so the busiest core's width = the blocking), and only re-deal which member carries which run:

  base         the real layout, untouched.
  req          members ranked by predicted B-arrival (see `late_key`), the longer runs to the earliest members
               (= the 2-column runs move to the latest members).
  conc         same rank; the earliest members are filled to the class's busiest width, the remainder lands on the
               latest member (34 units / 12 members / width 3: eleven 3s and one 1).
  revreq       control: the opposite rank (the longer runs to the latest) -- sanity check of the predictor.
  fillN_<pol>  N extra idle cores join each class (the spare core nearest its homes by near_key), then <pol>
               (req / conc) over the larger member set; the extra (fill) members rank latest.

Predicted lateness (late_key): a member in one of its class's home rows ranks by its NoC0 request hops on the row
ring ((hx - 0.5 - x) mod W, logical coordinates; larger = later), a member outside its home rows (a fill core) ranks
after every home-row member (it streams over other rows' links), among fill cores by near_key.
"""

from __future__ import annotations

import os

ORIG = {}


def _members(lay):
    m = {}
    for xy, (u, t0, w) in lay.items():
        if w:
            m.setdefault(u, []).append((t0, xy, w))
    return {u: sorted(v) for u, v in m.items()}


def make_variant(pd, variant: str):
    """variant = [fill<N>-]<key>_<pol>: key in hreq / req / oracle / rev<key>, pol in spread / conc."""
    orig = ORIG.setdefault(id(pd), pd.bank_layout)
    if variant in ("", "base"):
        return orig
    n_extra = n_drop = 0
    if variant.startswith("fill"):
        head, variant = variant.split("-", 1)
        n_extra = int(head[4:])
    if variant.startswith("drop"):  # dropK-: each class's K request-farthest home-row members idle; K spare cores join
        head, variant = variant.split("-", 1)
        n_drop = int(head[4:])
    key, pol = variant.split("_")
    rev = key.startswith("rev")
    key = key[3:] if rev else key
    measured = {}
    if key == "oracle":  # "x y b_end" lines (logical core, measured B end of the base layout)
        for line in open(os.environ["G1_ORDER"]):
            x, y, t = line.split()
            measured[(int(x), int(y))] = float(t)

    def bank_layout(geom, gx, rows, placement=None, fill=None):
        lay = orig(geom, gx, rows, placement=placement, fill=fill)
        if lay is None:
            return lay
        unit, U, sizes = pd.bank_classes(geom)
        homes = [[geom.bank_home[unit * u + i] for i in range(unit)] for u in range(U)]
        cap = max(w for _, _, w in lay.values())
        mem = {u: [xy for _, xy, _ in v] for u, v in _members(lay).items()}
        spare = [xy for xy, (_, _, w) in lay.items() if not w]
        for _ in range(n_drop):
            for u in range(U):
                if not spare or u not in mem:
                    continue
                home = [c for c in mem[u] if any(c[1] == hy for _, hy in homes[u])]
                far = max(home, key=lambda c: (min((hx - 0.5 - c[0]) % gx for hx, _ in homes[u]), c))
                mem[u].remove(far)
                xy = min(spare, key=lambda c: (_near(c, homes[u], gx, rows), c[1], c[0]))
                spare.remove(xy)
                mem[u].append(xy)
                spare.append(far)  # (after the pick: a dropped core never rejoins its own class)
        for _ in range(n_extra):
            for u in range(U):
                if spare and u in mem:
                    xy = min(spare, key=lambda c: (_near(c, homes[u], gx, rows), c[1], c[0]))
                    spare.remove(xy)
                    mem[u].append(xy)

        def req(c, u):  # NoC0 request +x hops on the row ring to the bank's DRAM column (just west of the home)
            return min((hx - 0.5 - c[0]) % gx for hx, _ in homes[u])

        def late_key(c, u):  # smaller = B lands earlier (predicted)
            near = _near(c, homes[u], gx, rows)
            if key == "req":
                return (req(c, u), near, c)
            if key == "hreq":
                home_row = any(c[1] == hy for _, hy in homes[u])
                return (0 if home_row else 1, req(c, u), near, c)
            if key == "oracle":
                return (measured.get(c, 1e9), c)
            raise ValueError(key)

        out = {xy: (0, 0, 0) for xy in lay}
        for u, ms in mem.items():
            n = len(ms)
            ranked = sorted(ms, key=lambda c: late_key(c, u))  # earliest first
            if rev:
                ranked = ranked[::-1]
            if pol == "spread":
                ws = [w for _, w in pd._even_runs(sizes[u], n)]  # longer first
            elif pol == "conc":
                ws, left = [], sizes[u]
                for i in range(n):
                    w = min(cap, left - (n - 1 - i))  # keep >= 1 for every later member
                    ws.append(w)
                    left -= w
            else:
                raise ValueError(pol)
            assert sum(ws) == sizes[u] and max(ws) <= cap and min(ws) >= 1, (u, ws)
            t0 = 0
            for xy, w in zip(ranked, ws):
                out[xy] = (u, t0, w)
                t0 += w
        return out

    return bank_layout


def _near(c, hs, gx, rows):  # the real "p" near_key: NoC0 response torus hops from the home
    return min((c[0] - hx) % gx + (c[1] - hy) % rows for hx, hy in hs)


def install(pd, monkeypatch):
    v = os.environ.get("G1_ASSIGN", "base")
    monkeypatch.setattr(pd, "bank_layout", make_variant(pd, v))
    return v
