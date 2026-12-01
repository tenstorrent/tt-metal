#!/usr/bin/env python3
"""Task 1073: reference values of the marks from task 1068's records (no clip is opened).

  ref1073.py   prints Chili's and our control's value of each mark, the thresholds, and how many clips on record pass
"""
import json
import math
import statistics as st

SM = "/home/smarton/fasth3/private/fine-noise/size-matched"


def load():
    rows = [json.loads(l) for l in open(f"{SM}/rows.jsonl")]
    widths = json.load(open(f"{SM}/widths.json"))
    return rows, widths


def per_clip(rows):
    clips = {}
    for r in rows:
        clips.setdefault(r["clip"], []).append(r)
    out = {}
    for c, rs in clips.items():
        out[c] = {"side": rs[0]["side"], "mode": rs[0]["mode"], "n": len(rs),
                  "P1": st.median(r["e1"] for r in rs), "P5": st.median(r["e5"] for r in rs),
                  "L": st.median(r["luma"] for r in rs), "F": st.median(r["F"] for r in rs),
                  "A": st.median(r["A"] for r in rs)}
    return out


def refs():
    rows, widths = load()
    pc = per_clip(rows)
    ours = {c: v for c, v in pc.items() if v["side"] == "ours"}
    chili = {c: v for c, v in pc.items() if v["side"] == "chili" and v["mode"] == "t2v"}
    ref = {}
    for m in ("P1", "P5", "L", "F", "A"):
        ref[m] = (st.median(v[m] for v in ours.values()), st.median(v[m] for v in chili.values()))
    ref["W"] = (st.median(widths[c] for c in ours), st.median(widths[c] for c in chili if widths.get(c)))
    return ref, ours, chili, widths, rows


if __name__ == "__main__":
    ref, ours, chili, widths, rows = refs()
    for m, (o, c) in ref.items():
        print(f"{m}: control {o:.2f}  Chili {c:.2f}  ratio {c / o:.2f}  half-way {math.sqrt(o * c):.2f}")
    half = {m: math.sqrt(o * c) for m, (o, c) in ref.items()}
    for name, grp in (("control", ours), ("chili", chili)):
        w = sum(1 for c in grp if widths.get(c) and widths[c] >= half["W"])
        nw = sum(1 for c in grp if widths.get(c))
        p = sum(1 for v in grp.values() if v["P1"] >= half["P1"] and v["P5"] >= half["P5"])
        l = sum(1 for v in grp.values() if v["L"] <= half["L"])
        print(f"{name}: W near {w}/{nw}  P near {p}/{len(grp)}  L near {l}/{len(grp)}")
    # fur at equal brightness: each window against Chili's t2v windows of other clips with luma within 10%
    cw = [r for r in rows if r["side"] == "chili" and r["mode"] == "t2v"]
    for name in ("ours", "chili"):
        res = {}
        for r in rows:
            if r["side"] != name or r["mode"] != "t2v":
                continue
            part = [q for q in cw if q["clip"] != r["clip"] and max(q["luma"], r["luma"]) / min(q["luma"], r["luma"]) <= 1.10]
            if len(part) >= 3 and len({q["clip"] for q in part}) >= 2:
                res.setdefault(r["clip"], []).append((r["F"] / st.median(q["F"] for q in part),
                                                      r["A"] / st.median(q["A"] for q in part)))
        line = []
        npass = 0
        for c, v in res.items():
            rf, ra = st.median(x[0] for x in v), st.median(x[1] for x in v)
            npass += rf <= 1.10 and ra <= 1.10
            line.append(f"{c} {rf:.2f}/{ra:.2f}")
        print(f"{name}: fur at equal brightness r_F/r_A per clip: " + "; ".join(line))
        print(f"{name}: fur near {npass}/{len(res)}")
