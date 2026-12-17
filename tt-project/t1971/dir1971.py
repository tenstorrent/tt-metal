#!/usr/bin/env python3
"""dir1971.py CELL: the direction of a cell's luma lines, from the rows pic1971.py made (no new read of a clip).

Per seed, in grey levels of the raw clip (0-255): the clip's mean luma minus the start picture's at frames
1, 2, 4, 8 and 24, off arm, on arm and on minus off; and the head shift (largest move of the mean luma away
from frame 0 over frames 1, 2, 4 and 8) with its sign. Reads read/<cell>/rows-<cell>.jsonl (seeds 42-44) and
read/<cell>n/rows-<cell>n.jsonl (seeds 45-50) under /home/smarton/fasth3/data/t1971.
"""
import json
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/t1971/read")
HEAD = (1, 2, 4, 8)


def rows(cell):
    out = []
    for lab in (cell, cell + "n"):
        p = D / lab / ("rows-%s.jsonl" % lab)
        if p.exists():
            out += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return out


def arm(r, name):
    a = r[name]
    pic = a["luma_mean"]["0"] - a["luma_fit"]["0"]  # the start picture's mean luma
    at = {k: a["luma0"] + a["luma_delta"][str(k)] - pic for k in HEAD + (24,)}
    at[0] = a["luma_fit"]["0"]
    head = max((a["luma_delta"][str(k)] for k in HEAD), key=abs)
    return at, head


def main(cell):
    print("| seed | f0 off / on | f1 off / on | f2 off / on | f4 off / on | f8 off / on | f8 on - off | "
          "f24 off / on | f24 on - off | head shift off / on (signed) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    d8, d24 = [], []
    for r in rows(cell):
        seed = r["tag"].rsplit("-s", 1)[1]
        (o, ho), (n, hn) = arm(r, "off"), arm(r, "on")
        d8.append(n[8] - o[8])
        d24.append(n[24] - o[24])
        cells = ["%+.2f / %+.2f" % (o[k], n[k]) for k in (0, 1, 2, 4, 8)]
        print("| %s | %s | %+.2f | %+.2f / %+.2f | %+.2f | %+.2f / %+.2f |" % (
            seed, " | ".join(cells), n[8] - o[8], o[24], n[24], n[24] - o[24], ho, hn))
    m = lambda v: sum(v) / len(v)
    print("\non - off, mean over %d seeds: f8 %+.2f, f24 %+.2f grey levels (minus: the on arm is darker)" % (
        len(d8), m(d8), m(d24)))
    print("on darker than off at f8 on %d of %d seeds, at f24 on %d of %d" % (
        sum(x < 0 for x in d8), len(d8), sum(x < 0 for x in d24), len(d24)))


if __name__ == "__main__":
    main(sys.argv[1])
