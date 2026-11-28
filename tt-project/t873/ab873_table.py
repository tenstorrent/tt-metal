#!/usr/bin/env python3
"""t873: the unprofiled swap on/off A/B from one or more runs of session blocks.

usage: ab873_table.py <dir with b<i>_<arm>/results.jsonl or out_<arm>*/results.jsonl> [--json <out.json>]

Arms: cut = cross-chip row-block swap on, nsw = swap off. A block is one pytest session of an arm (its own process and
kernel build); a row is one case of a block with its timed trace replays (all_ms) and eager calls (eager_all_ms).
Prints per case: every block's median, the arm's median over all replays, nsw - cut a call, x48 a sparse step, x384 a
10 s clip, and the spread between blocks of one arm (what a difference must exceed to count).
"""
import glob
import json
import os
import re
import statistics
import sys

CALLS_A_STEP, CALLS_A_CLIP = 48, 384


def blocks(root):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*", "results.jsonl"))):
        name = os.path.basename(os.path.dirname(d))
        m = re.match(r"b(\d+)_(cut|nsw)$", name) or re.match(r"out_()(cut|nsw)b?$", name)
        if not m:
            continue
        rows = {}
        for line in open(d):
            if line.strip():
                r = json.loads(line)
                rows[r["case"].split("/", 1)[1]] = r
        out.append({"block": name, "arm": m.group(2), "rows": rows})
    return out


def table(bl, field="all_ms"):
    res = {}
    cases = []
    for b in bl:
        for c in b["rows"]:
            if c not in cases:
                cases.append(c)
    for c in cases:
        arms = {}
        for b in bl:
            r = b["rows"].get(c)
            if r is None or not r.get(field):
                continue
            a = arms.setdefault(b["arm"], {"blocks": [], "all": []})
            a["blocks"].append({"block": b["block"], "median": statistics.median(r[field]), "n": len(r[field]),
                                "min": min(r[field]), "load1": (r.get("host") or {}).get("load1")})
            a["all"] += r[field]
        if "cut" not in arms or "nsw" not in arms:
            continue
        for a in arms.values():
            a["median"] = statistics.median(a["all"])
            meds = [x["median"] for x in a["blocks"]]
            a["block_spread"] = max(meds) - min(meds)
        d = arms["nsw"]["median"] - arms["cut"]["median"]
        res[c] = {"cut": arms["cut"], "nsw": arms["nsw"], "nsw_minus_cut_ms": d, "step_ms": d * CALLS_A_STEP,
                  "clip_s": d * CALLS_A_CLIP / 1e3,
                  "noise_ms": max(arms["cut"]["block_spread"], arms["nsw"]["block_spread"])}
    return res


def show(res, title):
    print(title)
    print(f"{'case':24} {'swap on':>8} {'swap off':>8} {'off-on':>7} {'x48 step':>9} {'x384 clip':>9} {'block spread':>12}  blocks (on | off)")
    for c, r in res.items():
        on = " ".join(f"{b['median']:.2f}" for b in r["cut"]["blocks"])
        off = " ".join(f"{b['median']:.2f}" for b in r["nsw"]["blocks"])
        print(f"{c:24} {r['cut']['median']:8.3f} {r['nsw']['median']:8.3f} {r['nsw_minus_cut_ms']:+7.3f} "
              f"{r['step_ms']:+8.1f}ms {r['clip_s']:+8.3f}s {r['noise_ms']:12.3f}  {on} | {off}")


if __name__ == "__main__":
    root = sys.argv[1]
    bl = blocks(root)
    print("blocks:", ", ".join(f"{b['block']}({len(b['rows'])})" for b in bl))
    traced, eager = table(bl), table(bl, "eager_all_ms")
    show(traced, "traced replays, ms a call (median over all replays of the arm's blocks)")
    show(eager, "eager calls (one sync a call), ms a call")
    if "--json" in sys.argv:
        json.dump({"traced": traced, "eager": eager}, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
