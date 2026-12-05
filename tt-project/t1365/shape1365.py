#!/usr/bin/env python3
"""Task 1365, Addition 3 of RULE-REFS.txt (for information, decides nothing): the shape of the 17 shifts.

usage: shape1365.py OURS.jsonl CHECK.jsonl REFS.jsonl OUT.txt
Per clip and series: correlation of its 17 shift ratios with the mean shape of our own pulsing clips (still window,
R >= 1.3, as served), and the rank of the stored alignment among the 17 rotations (1 = the stored one fits best).
"""
import json
import sys

import numpy as np

SER = [("text", "raw"), ("text", "comp"), ("leaves", "raw"), ("leaves", "comp")]


def load(p):
    return {r["tag"]: r for r in map(json.loads, open(p)) if r.get("fits")}


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def line(tag, r, tmpl, extra=None):
    out = []
    for w, k in SER:
        v = np.array(r[w][k]["sh17"])
        cs = [corr(np.roll(v, -j), tmpl[(w, k)]) for j in range(17)]
        rank = 1 + sum(c > cs[0] for c in cs[1:])
        s = "%s %s: corr %+.2f rank %d/17" % (w, "R" if k == "raw" else "Rc", cs[0], rank)
        if extra is not None:
            s += " (console-encode shape %+.2f)" % corr(v, np.array(extra[w][k]["sh17"]))
        s += " still=%s valid=%s" % ("yes" if r[w]["still"] else "no", "yes" if r[w]["valid"] else "no")
        out.append(s)
    return "%-34s %s" % (tag, " | ".join(out))


def main(ours_p, check_p, refs_p, out_p):
    ours, check, refs = load(ours_p), load(check_p), load(refs_p)
    tmpl, n = {}, {}
    for w, k in SER:
        vs = [np.array(r[w][k]["sh17"]) for r in ours.values() if r[w]["still"] and r[w]["R1360"] >= 1.3]
        tmpl[(w, k)], n[(w, k)] = np.mean(vs, 0), len(vs)
    cons = check.get("check-console-A-lx-s43")
    txt = ["Shape of the 17 shifts (RULE-REFS.txt Addition 3: for information, written after the rows were read; it",
           "decides nothing). corr = correlation of the clip's 17 shift ratios with the mean shape of our own pulsing",
           "clips (still window, ratio 1.3 or more, as served); rank = place of the stored alignment among the 17",
           "rotations of the clip's shape (1 = the stored one fits ours best). By chance: corr near 0, rank anywhere.",
           ""]
    for w, k in SER:
        txt.append("our shape %s %s (n=%d): %s" % (w, "R" if k == "raw" else "Rc", n[(w, k)],
                                                  " ".join("%.2f" % v for v in tmpl[(w, k)])))
    txt += ["", "== REFERENCES"]
    for tag in sorted(refs):
        txt.append(line(tag, refs[tag], tmpl, cons if tag.startswith("ttc") else None))
    txt += ["", "== OURS, RE-ENCODED (rule 7)"]
    for tag in sorted(check):
        txt.append(line(tag, check[tag], tmpl))
    txt += ["", "== OURS, AS SERVED (the still pulsing ones make the shape, so their own corr is high by construction)"]
    for tag in sorted(ours):
        txt.append(line(tag, ours[tag], tmpl))
    open(out_p, "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main(*sys.argv[1:])
