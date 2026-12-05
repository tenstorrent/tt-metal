#!/usr/bin/env python3
"""Task 1360, beside the rule: the pulse at latent-frame starts as an energy excess, for clips whose camera moves.

Not RULE-SEEDS.txt's measure (that one leaves out a window that is not still). Added 10:40 PST 12-05 after pass 1
showed the camera moves on 8 of 10 seeds. Under a move the plain-frame change is mostly motion, and a pulse adds to it
in squares, so this reads squares: e[t] = mean (d - mean d)^2 of the change into frame t, and for each latent-frame
start (t mod 17 in 5, 9, 13, t > 24) the excess of e[t] over the mean e of the plain frames within 3 frames of it.
  pulse = sqrt(max(0, mean excess))   grey levels, the size of the extra change at a latent-frame start
  plain = sqrt(mean e of plain frames)
  share = share of latent-frame starts whose excess is above 0 (no pulse: about one half)
Regions: the two windows of the rule and the whole frame.

  moving1360.py rows LIST.jsonl MOVE.jsonl     ex4 start-picture clips of every model (resumes by key)
  moving1360.py table MOVE.jsonl
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seeds1360 as S  # noqa: E402

OUT = S.JOIN + S.LATENT


def region(y, box):
    a, b, qw, qh = box
    e = np.full(len(y), np.nan)
    prev = y[S.T0, b:b + qh, a:a + qw].astype(np.float32)
    for t in range(S.T0 + 1, len(y)):
        cur = y[t, b:b + qh, a:a + qw].astype(np.float32)
        d = cur - prev
        d -= d.mean()
        e[t] = float((d * d).mean())
        prev = cur
    ex, plain = [], []
    for t in range(S.T0 + 1, len(y)):
        if t % 17 not in OUT:
            plain.append(e[t])
        if t % 17 in S.LATENT:
            nb = [e[n] for n in range(t - 3, t + 4) if n != t and S.T0 < n < len(y) and n % 17 not in OUT]
            if nb:
                ex.append(e[t] - float(np.mean(nb)))
    ex = np.asarray(ex)
    return dict(pulse=float(np.sqrt(max(0.0, ex.mean()))), plain=float(np.sqrt(np.mean(plain))),
                share=float((ex > 0).mean()), n=int(len(ex)))


def rows(lst, out):
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["key"] for l in open(out)}
    with open(out, "a") as f:
        for line in open(lst):
            e = json.loads(line)
            if e["key"] in done or e["scene"] != "ex4" or e["job"] != "s" or e["suf"] == "-c2":
                continue
            w, h = e["w"], e["h"]
            y = S.load_y(e["path"], w, h)
            if y is None or len(y) != S.NF:
                continue
            sx, sy = w / S.W0, h / S.H0
            r = {k: e[k] for k in ("key", "model", "label", "arm", "seed", "suf", "export", "w", "h", "src")}
            for name, (x0, y0, q) in S.WINDOWS.items():
                a, b, qq = int(x0 * sx), int(y0 * sy), int(q * sx)
                r[name] = region(y, (a, b, qq, qq))
                r[name]["still"] = bool(min(S.still(y, a, b, qq)) >= 0.90)
            r["full"] = region(y, (0, 0, w, h))
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("MOVE-DONE")


def table(path):
    rs = [json.loads(l) for l in open(path)]
    src = ["1317", "1324", "1315", "1328", "1334", "1352", "1280", "1236", "1320", "1321", "1205", "1360"]
    groups = collections.defaultdict(dict)
    for r in rs:
        g = (r["model"], "%dx%d" % (r["w"], r["h"]), r["export"])
        k = (r["arm"], r["seed"])
        rank = (src.index(r["src"]), r["suf"])
        if k not in groups[g] or rank < groups[g][k][0]:
            groups[g][k] = (rank, r)
    for g in sorted(groups):
        print("\n== beside (energy read): %s %s export %s | per seed: pulse/plain/share on the whole frame; * = text window still"
              % g)
        print("%-10s %7s %7s %6s %7s %7s  %s" % ("arm", "pulse", "plain", "share", "text", "leaves", "per seed"))
        for a in sorted({k[0] for k in groups[g]}):
            sel = [v[1] for k, v in sorted(groups[g].items()) if k[0] == a]
            m = lambda reg, key: float(np.mean([r[reg][key] for r in sel]))
            cells = " ".join("s%d%s:%.2f/%.2f/%.2f" % (r["seed"], "*" if r["text"]["still"] else "", r["full"]["pulse"],
                                                       r["full"]["plain"], r["full"]["share"]) for r in sel)
            print("%-10s %7.3f %7.3f %6.2f %7.3f %7.3f  %s" % (a, m("full", "pulse"), m("full", "plain"), m("full", "share"),
                                                             m("text", "pulse"), m("leaves", "pulse"), cells))


if __name__ == "__main__":
    if sys.argv[1] == "rows":
        rows(sys.argv[2], sys.argv[3])
    else:
        table(sys.argv[2])
