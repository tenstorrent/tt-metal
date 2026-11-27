#!/usr/bin/env python3
"""t847: read test_t847_start.py's results.jsonl (the stage-start experiment).

Usage: sum847a.py <results.jsonl> [<tree: gen numbers, e.g. 9,14>] [<min ms, 30>] [<max depth, 6>]
Prints one line per gen (phase, arm, seed, wall, the time each denoise step ended and the gaps between them), then
per phase and arm the median time per gen of every call name whose median reaches 20 ms in some phase (a call's
time includes the calls it makes), then the call tree of the listed gens (calls of at least <min ms>, by start).
"""
import collections
import json
import statistics
import sys


def main(path, tree="", min_ms="30", max_depth="6"):
    recs = [json.loads(line) for line in open(path) if line.strip()]
    per = collections.defaultdict(lambda: collections.defaultdict(list))  # (phase, k) -> name -> [s per gen]
    for r in recs:
        ends = r["step_end_s"]
        gaps = [round(b - a, 3) for a, b in zip([0.0] + ends, ends)]
        print(
            f"gen {r['n']:2d} {r['phase']:18s} k{r['k']} s{r['seed']} wall {r['wall_s']:6.3f} denoise "
            f"{r['sections_s'].get('denoising', 0):6.3f} step gaps {gaps} export {r.get('export_s', '-')}"
        )
        if r.get("calls"):
            total = collections.Counter()
            for name, _where, _start, dur, _depth in r["calls"]:
                total[name] += dur
            for name, s in total.items():
                per[(r["phase"], r["k"])][name].append(s)
            per[(r["phase"], r["k"])]["(gens)"].append(1)
    cols = list(per)
    med = {c: {n: statistics.median(v + [0.0] * (len(per[c]["(gens)"]) - len(v))) for n, v in per[c].items()} for c in cols}
    names = sorted({n for c in cols for n, v in med[c].items() if v >= 0.02 and n != "(gens)"}, key=lambda n: -max(med[c].get(n, 0) for c in cols))
    print("\nmedian s per gen by call name; columns: " + "  ".join(f"{p}/k{k}" for p, k in cols))
    for n in names:
        print("  " + " ".join(f"{med[c].get(n, 0):7.3f}" for c in cols) + f"  {n}")
    want = {int(x) for x in tree.split(",") if x}
    for r in recs:
        if r["n"] in want and r.get("calls"):
            print(f"\ngen {r['n']} {r['phase']} k{r['k']} s{r['seed']}: step ends {r['step_end_s']}")
            for name, where, start, dur, depth in sorted(r["calls"], key=lambda c: (c[2], c[4])):
                if dur * 1e3 >= float(min_ms) and depth <= int(max_depth):
                    print(f"  {start:8.3f} {dur:7.3f} {'. ' * depth}{name}  <- {where}")
            for line in r["log"]:
                print("  log: " + line[:240])


if __name__ == "__main__":
    main(*sys.argv[1:5])
