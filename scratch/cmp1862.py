"""Clip hashes and seconds of a tree's arms beside their reference arms: cmp1862.py tree-<sha12>."""
import json, os, sys

O = "/home/smarton/fasth3/data/flash-ref-overhead/out"
REF = {
    "cs4": ("tree-721c4cfd08d2", "cs4o"),
    "c4": ("tree-721c4cfd08d2", "c4"),
    "cs": ("tree-dc803793a692", "cs"),
    "c": ("tree-dc803793a692", "c"),
}


def rows(tree, arm):
    p = f"{O}/{tree}/{arm}/results.jsonl"
    if not os.path.exists(p):
        return []
    return [
        r
        for r in map(json.loads, filter(str.strip, open(p)))
        if r.get("seed") in (42, 43, 44) and r.get("kind") != "warm"
    ]


tree = sys.argv[1]
for arm, (rt, ra) in REF.items():
    mine, ref = rows(tree, arm), rows(rt, ra)
    if not mine:
        print(f"| {arm} | not run | | | |")
        continue
    same = [m["sha"] == r["sha"] for m, r in zip(mine, ref)]
    verdict = "byte-equal" if len(mine) == len(ref) == 3 and all(same) else f"DIFFERS {same}"
    secs = " / ".join(f"{m['wall_s']:.2f}" for m in mine)
    rsecs = " / ".join(f"{r['wall_s']:.2f}" for r in ref)
    load = max(m.get("load1", 0) for m in mine)
    print(f"| {arm} | {verdict} with {ra} of {rt[5:]} | {secs} | {rsecs} | {load} |")
