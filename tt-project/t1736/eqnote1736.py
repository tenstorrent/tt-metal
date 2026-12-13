#!/usr/bin/env python3
"""Task 1736, message id 5185: flicker and pulse of the first+last arms on both encodes, from post/eq23/EQ-<arm>.txt.
eqnote1736.py [out file]: prints the table and the mechanical read (which arm has the least excess over stock per encode)."""
import pathlib
import re
import sys

E = pathlib.Path("/home/smarton/fasth3/data/flash-sol/post/eq23")
ARMS = [("sol6", "all 6, tau 1.25"), ("sol5d1", "2-6, tau 1.25 (first dense)"), ("sol36", "3-6, tau 1.25"), ("sol46", "4-6, tau 1.25"),
        ("sol56", "5-6, tau 1.25"), ("sol36t10", "3-6, tau 1.0"), ("sol46t10", "4-6, tau 1.0"), ("sol56t10", "5-6, tau 1.0")]
LINES = ["flicker sign text", "flicker leaves", "pulse still amp"]
ENC = {"as delivered (crf 17)": "d", "re-encoded (crf 23)": "e"}


def read(arm):
    got = {}
    f = E / f"EQ-{arm}.txt"
    for l in f.read_text().splitlines() if f.exists() else []:
        for name in LINES:
            for enc, k in ENC.items():
                if l.startswith(name) and enc in l:
                    got[(name, k)] = [(float(a), float(b)) for a, b in re.findall(r"([\d.]+) / ([\d.]+)", l.split(enc, 1)[1])]
    return got


def cell(v):
    return " \\| ".join(f"{a:.3f} / {b:.3f}" for a, b in v) if v else "pending"


def excess(v):
    return sum(a - b for a, b in v) / len(v) if v else None


out = ["Flicker and pulse on both encodes, first+last, arm / stock per seed 42 | 43 | 44 (as delivered = our export at crf 17; "
       "crf 23 = arm and stock re-encoded with the same x264 line at crf 23). Detail and sharpness lines stay on the delivered clips.", "",
       "| arm (SOL on forwards) | line | as delivered (crf 17) | re-encoded (crf 23) |", "|---|---|---|---|"]
ex = {}
for arm, label in ARMS:
    g = read(arm)
    for name in LINES:
        out.append(f"| {label} | {name} | {cell(g.get((name, 'd')))} | {cell(g.get((name, 'e')))} |")
        ex[(arm, name)] = (excess(g.get((name, "d"))), excess(g.get((name, "e"))))
out.append("")
done = [a for a, _ in ARMS if all(ex[(a, n)][1] is not None for n in LINES)]
pend = [l for a, l in ARMS if a not in done]
if pend:
    out.append("crf 23 pending: " + "; ".join(pend) + ".")
lab = dict(ARMS)
for name in LINES:
    rows = [(a, ex[(a, name)]) for a in done]
    if not rows:
        continue
    od = [a for a, _ in sorted(rows, key=lambda r: r[1][0])]
    oe = [a for a, _ in sorted(rows, key=lambda r: r[1][1])]
    out.append(f"{name}, mean excess over stock, as delivered -> crf 23: "
               + "; ".join(f"{lab[a]} {d:+.3f} -> {e:+.3f}" for a, (d, e) in rows)
               + f". Least at crf 23: {lab[oe[0]]}; as delivered: {lab[od[0]]}; order of arms " + ("the same" if od == oe else "differs") + " on the two encodes.")
text = "\n".join(out) + "\n"
if len(sys.argv) > 1:
    pathlib.Path(sys.argv[1]).write_text(text)
print(text, end="")
print(f"EQNOTE1736 done={len(done)} pending={len(pend)}")
