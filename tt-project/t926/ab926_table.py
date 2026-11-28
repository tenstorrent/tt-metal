#!/usr/bin/env python3
"""t926: the per-call A/B of the sparse ring SDPA's balance planning, from ab926.sh's results.jsonl.

usage: ab926_table.py [results.jsonl] [--json out.json]     (default /home/smarton/fasth3/data/t926/ab/results.jsonl)

One line of the file is one block (one python process of one arm, its timed trace replays in `ms`). Per arm:
n blocks, the median of the blocks' medians (ms a call), the mean and the min over all calls, the delta to serial
(median of block medians, ms a call, negative = faster), the spread of the block medians (what a delta must exceed
to count), and the block medians in order. The last line says whether every hash of the op output is the same.
"""
import json
import statistics
import sys

ORDER = ["serial", "group5", "group0", "group3", "group10"]
DEFAULT = "/home/smarton/fasth3/data/t926/ab/results.jsonl"


def load(path):
    rows = []
    for line in open(path):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a half-written last line of a killed block
    return rows


def summary(rows):
    arms = {}
    for r in sorted(rows, key=lambda r: (r["round"], ORDER.index(r["arm"]) if r["arm"] in ORDER else 99)):
        arms.setdefault(r["arm"], []).append(r)
    out = {}
    for a, bl in arms.items():
        meds = [statistics.median(b["ms"]) for b in bl]
        calls = [x for b in bl for x in b["ms"]]
        out[a] = {
            "n_blocks": len(bl),
            "median_of_block_medians": statistics.median(meds),
            "mean": statistics.mean(calls),
            "min": min(calls),
            "block_spread": max(meds) - min(meds),
            "block_medians": meds,
            "load1": [b.get("load1") for b in bl],
        }
    base = out.get("serial")
    for a, s in out.items():
        s["delta_vs_serial"] = None if base is None else s["median_of_block_medians"] - base["median_of_block_medians"]
    return out


def same_output(rows):
    hashes = {r.get("out_sha256") for r in rows}
    return bool(rows) and None not in hashes and len(hashes) == 1, sum(1 for r in rows if not r.get("out_sha256"))


def main(argv):
    argv = list(argv)
    jpath = argv.pop(argv.index("--json") + 1) if "--json" in argv else None
    args = [a for a in argv if a != "--json"]
    path = args[0] if args else DEFAULT
    rows = load(path)
    s = summary(rows)
    print(f"{path}: {len(rows)} blocks")
    print(f"{'arm':8} {'n':>2} {'median ms':>10} {'mean ms':>9} {'min ms':>8} {'vs serial':>10} {'spread':>7}  block medians")
    for a in sorted(s, key=lambda a: ORDER.index(a) if a in ORDER else 99):
        x = s[a]
        d = "" if x["delta_vs_serial"] is None else f"{x['delta_vs_serial']:+.3f}"
        print(
            f"{a:8} {x['n_blocks']:>2} {x['median_of_block_medians']:10.3f} {x['mean']:9.3f} {x['min']:8.3f} "
            f"{d:>10} {x['block_spread']:7.3f}  {' '.join(f'{m:.2f}' for m in x['block_medians'])}"
        )
    ok, missing = same_output(rows)
    if missing:
        print(f"note: {missing} of {len(rows)} blocks have no output hash")
    print(f"same_output: {'yes' if ok else 'no'}")
    if jpath:
        json.dump({"arms": s, "same_output": ok}, open(jpath, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
