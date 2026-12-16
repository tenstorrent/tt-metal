#!/usr/bin/env python3
"""nine1971.py <cell>: the nine-seed lines of the coordinator's rule of 11:03 PST for st5p4, st10p4 and tx10p4
(seeds 42-44 from read/<cell>, seeds 45-50 from read/<cell>n). The bar of a line is off's seed SD of seeds 42-44
(the bar of the rows the rule was written on); off's SD over the nine seeds is printed beside it, and where the two
readings differ the stricter one decides (written in NOTES.md before the clips of seeds 45-50 were opened).
The look and the CPU VBench line are not judged here."""
import json, statistics as st, sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/t1971")
cell = sys.argv[1]
a = [json.loads(l) for l in open(D / "read" / cell / ("rows-%s.jsonl" % cell))]
b = [json.loads(l) for l in open(D / "read" / (cell + "n") / ("rows-%sn.jsonl" % cell))]
rows = a + b
L, R = rows[0]["names"]
assert all(tuple(r["names"]) == (L, R) for r in rows) and L == "off", (L, R)
seeds = [r["tag"].rsplit("-s", 1)[1] for r in rows]
assert seeds == [str(s) for s in range(42, 51)], seeds
hs = lambda x: max(abs(x["luma_delta"][k]) for k in ("1", "2", "4", "8"))
fmt = lambda v, n=2: " ".join(("%+." + str(n) + "f") % x for x in v)


def rule(name, get, worse, allowed, n=2):
    lv, rv = [get(r[L]) for r in rows], [get(r[R]) for r in rows]
    d = [y - x for x, y in zip(lv, rv)]
    m = st.mean(d)
    out = []
    for label, bar in (("bar of seeds 42-44", st.stdev(lv[:3])), ("off's SD over nine seeds", st.stdev(lv))):
        over = [s for s, x in zip(seeds, d) if x * worse > bar]
        ok = m * worse <= bar and len(over) <= allowed
        out.append((label, bar, over, ok))
    print("%s on - off by seed 42-50: %s | mean %+.*f" % (name, fmt(d, n), n + 1, m))
    for label, bar, over, ok in out:
        print("  %s %.*f: mean %s, %d of 9 seeds past it (%s; at most %d): %s" % (
            label, n, bar, "within" if m * worse <= bar else "PAST", len(over), ",".join("s" + s for s in over) or "none",
            allowed, "pass" if ok else "MISS"))
    print("  line: %s" % ("pass" if all(o[3] for o in out) else "MISS" if not any(o[3] for o in out) else
                         "MISS by the stricter reading (the two bars differ)"))


sw = [r["bg"]["left"]["swim_mean"] for r in rows]
ratio = [r["bg"]["ratio_mean"] for r in rows]
print("%s nine seeds" % cell)
print("background ratio on/off by seed 42-50: %s | valid on every seed: %s" % (
    " ".join("%.3f" % x for x in ratio), all(r["bg"]["valid"] for r in rows)))
res = []
for label, v, idx in (("nine-seed band", sw, range(9)), ("band of seeds 42-44", sw[:3], range(3)), ("band of seeds 45-50", sw[3:], range(3, 9))):
    spread = st.stdev(v) / st.mean(v)
    lo, hi = 1 - 2 * spread, min(1 + 2 * spread, 1.25)
    bad = [seeds[i] for i in idx if ratio[i] > hi]
    low = [seeds[i] for i in idx if ratio[i] < lo]
    res.append(not bad)
    print("  %s %.3f-%.3f (off SD/mean %.3f): over %s, under %s" % (label, lo, hi, spread, ",".join(bad) or "none", ",".join(low) or "none"))
print("  line: %s" % ("pass" if all(res) else "MISS"))
if cell == "fl6":
    # message id 6722: still-pixel flicker on minus off, fixed bar 0.22: mean within it, at most 2 of 9 seeds over it,
    # no seed over 0.44 (twice the bar)
    lv, rv = [r[L]["flicker"] for r in rows], [r[R]["flicker"] for r in rows]
    d = [y - x for x, y in zip(lv, rv)]
    over = [s for s, x in zip(seeds, d) if x > 0.22]
    twice = [s for s, x in zip(seeds, d) if x > 0.44]
    m = st.mean(d)
    print("still-pixel flicker (h3, own mask) off by seed 42-50: %s" % " ".join("%.3f" % x for x in lv))
    print("still-pixel flicker (h3, own mask) on  by seed 42-50: %s" % " ".join("%.3f" % x for x in rv))
    print("  on - off: %s | mean %+.3f (bar 0.22: %s)" % (fmt(d, 3), m, "within" if m <= 0.22 else "PAST"))
    print("  over 0.22: %d of 9 (%s; at most 2) | over 0.44: %s (none allowed)" % (
        len(over), ",".join("s" + s for s in over) or "none", ",".join("s" + s for s in twice) or "none"))
    print("  line: %s" % ("pass" if m <= 0.22 and len(over) <= 2 and not twice else "MISS"))
    lu = [r[R]["sound"]["lufs"] - r[L]["sound"]["lufs"] for r in rows]
    print("loudness on - off (LU) by seed 42-50: %s | over 1 LU: %s" % (
        fmt(lu), ",".join("s" + s for s, x in zip(seeds, lu) if abs(x) > 1) or "none"))
elif cell.startswith("fl5"):
    # nine-seed rule of fl5 and fl5p4 (09:47 PST): the median of the nine per-seed background ratios is at most 1.25;
    # the lamp count is a blind look (lampsheets1971.sh), not judged here
    med = st.median(ratio)
    print("  fl5 rule: median ratio %.3f (at most 1.25): %s | seeds over 1.25: %s" % (
        med, "pass" if med <= 1.25 else "MISS", ",".join(s for s, x in zip(seeds, ratio) if x > 1.25) or "none"))
    lu = [r[R]["sound"]["lufs"] - r[L]["sound"]["lufs"] for r in rows]
    print("loudness on - off (LU) by seed 42-50: %s | over 1 LU: %s" % (
        fmt(lu), ",".join("s" + s for s, x in zip(seeds, lu) if abs(x) > 1) or "none"))
    rule("head shift f1-8", hs, +1, 2)
elif cell.startswith("st"):
    rule("head shift f1-8", hs, +1, 2)
else:
    rule("detail (lap) f24", lambda x: x["lap"]["24"], -1, 3, 1)
