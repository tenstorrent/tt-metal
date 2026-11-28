#!/usr/bin/env python3
"""t874: per-core rows of #840's profile (reduced.json keeps only a chip's mean, max and min).

  percore874.py <out_dir of the profile> <out.json> [case substring ...]

For each sparse case, chip and kernel run: kind, start after the chip's launch start, life, the time sums (slot:
[ms, count]) and the per-iteration start and end marks, each the mean over the case's last 3 launches. CPU only.
"""
import json
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t840"))
from reduce840 import assign, kind_of, launch_type, load, sessions  # noqa: E402


def rows(launches, ms):
    rep = launches[-3:]
    by = defaultdict(list)
    for l in rep:
        for key, r in l["cores"].items():
            by[(key, kind_of(key, r))].append((l["t0"], r))
    out = []
    for (key, kind), rs in by.items():
        slots, start, end = {}, {}, {}
        for s in set().union(*(r["slots"] for _, r in rs)):
            c = st.mean(r["slots"].get(s, (0, 0))[0] for _, r in rs)
            v = st.mean(ms(r["slots"].get(s, (0, 0))[1]) for _, r in rs)
            if s < 16 or 34 <= s < 50:
                i, k = (s if s < 8 else s - 26, 0) if s < 8 or 34 <= s < 42 else (s - 8 if s < 16 else s - 34, 1)
                if c:
                    (end if k else start)[i] = round(v, 5)
            elif s != 33:
                slots[s] = [round(v, 5), round(c, 2)]
        out.append({"x": key[0], "y": key[1], "risc": key[2], "kind": kind, "n": len(rs),
                    "start": round(st.mean(ms(r["t0"] - t0) for t0, r in rs), 5),
                    "life": round(st.mean(ms(r["kern"]) for _, r in rs), 5),
                    "slots": slots, "s": [start.get(i) for i in range(16)], "e": [end.get(i) for i in range(16)]})  # fmt: skip
    return out


def main(out_dir, dest, subs):
    res, freq = {}, None
    for path, order in sessions(out_dir):
        freq, chips = load(path)
        ms = lambda cyc: cyc / (freq * 1e3)
        typed = any(r["slots"].get(33, (0, 0))[1] for ls in chips.values() for l in ls for r in l["cores"].values())
        for dev, launches in sorted(chips.items()):
            for case, ls in assign(order, launches, typed).items():
                if not ls or len(ls) < 3 or launch_type(ls[-1]) != "sparse" or (subs and not any(s in case for s in subs)):
                    continue
                res.setdefault(case, {})[str(dev)] = rows(ls, ms)
    json.dump({"freq": freq, "cases": res}, open(dest, "w"))
    for case, chips in res.items():
        print(case, len(chips), "chips", sum(len(v) for v in chips.values()), "rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
