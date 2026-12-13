#!/usr/bin/env python3
"""Task 1736: a text arm judged by the 00:14 PST addendum (RULE-ADDENDUM.md): the arm on its own, each seed
against stock's own range over seeds 42, 43, 44. Reads the pair's rule table (flicker, pulse, held frames, swim),
the VBench logs and the look folder's clips (sharpness, detail1736.py). No allowance: a value on the worse side of
the worst stock seed is a MISS by its distance from that seed; no value on a seed = n/a.
usage: addendum1736.py <arm, e.g. sol6t10> <look letter, e.g. T>
"""
import glob, json, os, re, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import detail1736 as dt  # noqa: E402  (its loop over argv is empty here)

D = "/home/smarton/fasth3/data/flash-sol/post"
LOOK = "/home/smarton/fasth3/private/flash-sol/clips"
SEEDS = (42, 43, 44)
arm, letter = sys.argv[1], sys.argv[2]
rows = []  # (line, worse 'higher'|'lower', {seed: arm value}, {seed: stock value}, fmt)

order, cell = [], re.compile(r"(?<![\w.])(?:n/a|(-?\d[\d.]*)/(-?\d[\d.]*))(?![\w.])")
_t = f"{D}/RULE-fl1736-{arm}-vs-fl1736-stock-mos-n243-f6-t.txt"   # the text snapshot, where a first+last rows job of the pair followed
for ln in open(_t if os.path.exists(_t) else f"{D}/RULE-fl1736-{arm}-vs-fl1736-stock.txt"):
    m = re.search(r"seeds ((?:\d+ ?)+)\.", ln)
    if m and not order:
        order = [int(x) for x in m.group(1).split()]
    for key, name, fmt in (("1 FLICKER still area, own", "flicker, own still area", "%.2f"), ("2 PULSE whole frame amp", "pulse, whole frame", "%.3f"),
                           ("3 HELD FRAMES", "held frames %", "%.1f"), ("swim px a frame", "background swim px a frame", "%.3f"),
                           ("camera px a frame", "(camera px a frame, no line)", "%.1f")):
        if ln.startswith(key):
            cs = [c for c in cell.finditer(ln[40:])][: len(order)]
            a = {s: float(c.group(1)) for s, c in zip(order, cs) if c.group(1)}
            b = {s: float(c.group(2)) for s, c in zip(order, cs) if c.group(2)}
            rows.append((name, "higher", a, b, fmt))


def vb(lab, s, kind, dim):
    for f in glob.glob(f"{D}/vb/{lab}-s{s}-{kind}.log"):
        for ln in open(f):
            if ln.startswith("VB "):
                return json.loads(ln[3:]).get(dim)
    return None


for dim, kind in (("imaging_quality", "fast"), ("motion_smoothness", "ms"), ("subject_consistency", "fast"), ("background_consistency", "fast")):
    a = {s: vb(f"fl1736-{arm}", s, kind, dim) for s in SEEDS}
    b = {s: vb("fl1736-stock", s, kind, dim) for s in SEEDS}
    rows.append((f"VBench {dim.replace('_', ' ')}", "lower", {s: v for s, v in a.items() if v is not None}, {s: v for s, v in b.items() if v is not None}, "%.4f"))

det = {}
for lab, L in (("arm", letter), ("stock", "A")):
    for s in SEEDS:
        f = glob.glob(f"{LOOK}/{L}-*-text-s{s}.mp4")
        if f:
            fs = dt.frames(f[0])
            if len(fs) == len(dt.FR):
                det[lab, s] = ([dt.hair(y) for y in fs], [dt.edge(y) for y in fs])
for k, kind in enumerate(("hair-scale", "edge-scale")):
    for i, fr in enumerate(dt.FR):
        rows.append((f"sharpness {kind} detail, frame {fr}", "lower", {s: det["arm", s][k][i] for s in SEEDS if ("arm", s) in det},
                     {s: det["stock", s][k][i] for s in SEEDS if ("stock", s) in det}, "%.2f"))

print(f"arm fl1736-{arm} (look letter {letter}) on its own against stock's range over seeds {SEEDS}; arm/stock per seed; no allowance")
print(f"{'line':42} " + " ".join(f"{'seed ' + str(s):>22}" for s in SEEDS) + f"  {'stock range':>17}  verdict")
for name, worse, a, b, fmt in rows:
    if not b:
        print(f"{name:42} n/a: no stock value"); continue
    lo, hi = min(b.values()), max(b.values())
    cells, v = [], []
    for s in SEEDS:
        if s not in a:
            cells.append("n/a"); v.append("n/a"); continue
        x = a[s]; d = x - hi if worse == "higher" else lo - x
        cells.append(f"{fmt % x}/{(fmt % b[s]) if s in b else 'n/a'}")
        v.append("hold" if d <= 0 else f"MISS {fmt % d}")
    miss = sum(x.startswith("MISS") for x in v)
    out = "no line" if name.startswith("(") else (f"MISS on {miss} of {sum(x != 'n/a' for x in v)}" if miss else f"holds on {sum(x == 'hold' for x in v)} of {sum(x != 'n/a' for x in v)}")
    print(f"{name:42} " + " ".join(f"{c:>22}" for c in cells) + f"  {fmt % lo:>8}-{fmt % hi:<8}  {out}: " + " / ".join(v))
