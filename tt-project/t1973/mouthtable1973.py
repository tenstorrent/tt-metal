#!/usr/bin/env python3
"""Task 1973: mouth motion inside the line, inside the extra words and in the quiet rest of each hybrid voice clip.

  python mouthtable1973.py WORDS-HV.jsonl MOUTH.jsonl [OUT.jsonl]
Per clip and span: d_mouth (mean change a frame of the mouth box, grey levels), d_brow (the same of the forehead box:
head motion), and open_sd (how much the share of dark mouth pixels varies, x100).
"""
import json, statistics, sys
from pathlib import Path

import numpy as np

PAD = 0.15


def stats(m, mask):
    if mask.sum() < 6:
        return None
    return {"s": round(float(mask.sum()) / m["fps"], 2), "d_mouth": round(float(m["dm"][mask].mean()), 2),
            "d_brow": round(float(m["db"][mask].mean()), 2), "open_sd": round(100 * float(m["op"][mask].std()), 2)}


def main():
    words = {json.loads(l)["tag"]: json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()}
    out = []
    for l in Path(sys.argv[2]).read_text().splitlines():
        r = json.loads(l)
        w = words.get(r["tag"])
        if not w or "line_span" not in w:
            continue
        m = {"fps": r["fps"], "dm": np.array(r["d_mouth"]), "db": np.array(r["d_brow"]), "op": np.array(r["open"][1:])}
        t = (np.arange(m["dm"].size) + 0.5) / r["fps"]
        line = (t >= w["line_span"][0]) & (t <= w["line_span"][1])
        extra = np.zeros_like(line)
        for ws in (w["extra_before"], w["extra_after"]):
            if ws:
                extra |= (t >= ws[0][1]) & (t <= ws[-1][2])
        sound = np.zeros_like(line)
        for a, b in [(x[1], x[2]) for x in w["words"]] + [tuple(s) for s in w["detector_segments"]]:
            sound |= (t >= a - PAD) & (t <= b + PAD)
        row = {"tag": r["tag"], "line": stats(m, line), "extra": stats(m, extra & ~line), "quiet": stats(m, ~sound)}
        out.append(row)
        print(json.dumps(row))
    for k in ("line", "extra", "quiet"):
        v = [r[k] for r in out if r[k]]
        if v:
            print(k, "clips", len(v), "median d_mouth", round(statistics.median(x["d_mouth"] for x in v), 2),
                  "median d_brow", round(statistics.median(x["d_brow"] for x in v), 2),
                  "median open_sd", round(statistics.median(x["open_sd"] for x in v), 2))
    both = [r for r in out if r["line"] and r["extra"]]
    if both:
        print("extra / line d_mouth, each clip:", [(r["tag"], round(r["extra"]["d_mouth"] / r["line"]["d_mouth"], 2)) for r in both])
    q = [r for r in out if r["line"] and r["quiet"]]
    if q:
        print("quiet / line d_mouth, each clip:", [(r["tag"], round(r["quiet"]["d_mouth"] / r["line"]["d_mouth"], 2)) for r in q])
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text("".join(json.dumps(r) + "\n" for r in out))


if __name__ == "__main__":
    main()
