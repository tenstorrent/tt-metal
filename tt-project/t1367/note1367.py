#!/usr/bin/env python3
"""Task 1367: the one-line notes post1367.sh sends by itself (model-free), read from the arm's verdict and rows.

  note1367.py early <arm>   exit 0 and the line once the arm's 10 seeds have head rows (rule line a2) and fur rows
                            (rule line d); exit 1 before that
  note1367.py first <arm>   exit 0 and the FIRST line once rule lines a2 and g are both known on 10 seeds; else exit 1
  note1367.py rows          the same facts of both arms as text, whatever is known (for the hand-off)

Reads only grid10b (verdict-<arm>.json, rows/noise-<arm>.json, rows/head.jsonl). The rule is RULE-GRID10.txt,
unchanged; this script judges nothing, it prints what measure1367.py wrote.
"""
import json
import sys
from pathlib import Path

G = Path("/home/smarton/fasth3/private/blur-olderos/grid10b")
NODES = {"g16": "0 8 16 31 32", "g24": "0 8 24 31 32"}
SEEDS = range(42, 52)


def load(arm):
    v, n = G / f"verdict-{arm}.json", G / "rows" / f"noise-{arm}.json"
    if not (v.exists() and n.exists()):
        return None, 0
    same = sum(1 for r in json.loads(n.read_text()).values() if r.get("same"))
    return json.loads(v.read_text()), same


def travel(arm):
    head = {}
    p = G / "rows" / "head.jsonl"
    for line in p.read_text().splitlines() if p.exists() else []:
        r = json.loads(line)
        head[r["name"]] = r
    out = {}
    for a in ("sv", arm):
        t = [head.get(f"q7a-ex4fl-10-{a}-s{s}-raw", {}).get("r48", {}).get("T") for s in SEEDS]
        out[a] = sum(t) / len(t) if None not in t else None
    return out


def three(v):
    return "/".join("n/a" if x is None else "%.2f" % x for x in v)


def word(h):
    return "open" if h is None else ("holds" if h else "MISSES")


def a2_text(arm, v):
    a2, t = v["a2"], travel(arm)
    mean = "" if None in t.values() else "; mean travel %.1f px served, %.1f px %s" % (t["sv"], t[arm], arm)
    return "line a2 (head travel, frames 1-8): further on %d of 10 seeds%s, limit 5: %s%s" % (
        len(a2["further"]), " (%s)" % " ".join(map(str, a2["further"])) if a2["further"] else "", word(a2["holds"]), mean)


def fur_text(arm, v):
    d = v["d"]
    return "head-fur detail at frames 8/24/120 (raw export): served %s, %s %s, TT Console %s (line d %s)" % (
        three(d["served"]), arm, three(d[arm]), three(d["console"]), word(d["holds"]))


def g_text(arm, v):
    g = v["g"]
    dd = g["dims"].get("dynamic_degree", {})
    if not g.get("complete"):
        return "line g (VBench): scores not all in"
    miss = [k for k, r in g["dims"].items() if not r["holds"]]
    return "line g (VBench): dynamic_degree %.2f served, %.2f %s (limit -0.10); %s: %s" % (
        dd["served"], dd[arm], arm, "no dimension under its limit" if not miss else "under the limit on " + ", ".join(miss),
        word(g["holds"]))


def main(a):
    if a[:1] == ["rows"]:
        for arm in NODES:
            v, same = load(arm)
            if not v:
                print(f"{arm}: no verdict yet")
                continue
            print(f"{arm} (nodes {NODES[arm]}; noise equal to served's on {same} of 10 seeds): {a2_text(arm, v)}; "
                  f"{g_text(arm, v)}; {fur_text(arm, v)}")
        return 0
    kind, arm = a
    v, same = load(arm)
    if not v or same < 10 or v["a2"]["holds"] is None or v["d"]["holds"] is None:
        return 1
    if kind == "first":
        if not v["g"].get("complete"):
            return 1
        print(f"FIRST: task 1367, old Eros 4 forwards, grid {arm} (nodes {NODES[arm]}) against served on 10 seeds, same "
              f"noise, rule RULE-GRID10: {a2_text(arm, v)}; {g_text(arm, v)}; {fur_text(arm, v)}. "
              f"Table: {G}/TABLE-{arm}.txt")
    else:
        print(f"task 1367: grid {arm} (nodes {NODES[arm]}) against served on 10 seeds, same noise, first rows: "
              f"{a2_text(arm, v)}; {fur_text(arm, v)}. Line g waits on the scoring.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
