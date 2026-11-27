#!/usr/bin/env python3
"""sum769b.py <out dir>...: tables from the batched A/B driver's results (test_t769_batch.py), as markdown.

Per length and arm, over warm clips (`cold` = the arm's first clip of a job, which compiles programs): the median
of each clip's median forward 2..N (ms/step), mean denoising and wall seconds. Then paired differences: an arm's
clip against the reference arm's clip of the same job, round, case and seed, so both ran on one node after one
model load. Stage 1 = balanced against base; stage 2 = each LoFi arm against balanced. Each pair line also splits
the wall change into the steps (forwards 2..N), the first forward, the sections outside denoising and the rest.
Last, the per-op time per step from the diag clips (cross-chip matmuls, by op).
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REF = {"balanced": "base", "ffup": "balanced", "qkv": "balanced", "lofi": "balanced", "rail": "balanced"}
ORDER = ["base", "balanced", "ffup", "qkv", "lofi", "rail"]
KEEP_MS = 38.0  # the spec's stop rule at 10 s: a stage or family under it is shelved


def case_of(rec):
    return rec["tag"].split("_t2v_")[1].rsplit("_s", 1)[0]


def step_ms(rec):
    return 1000 * st.median(rec["steps"][1:])


def mean_se(xs):
    return st.mean(xs), (st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan"))


def main(dirs):
    recs, diags = [], []
    for d in map(Path, dirs):
        recs += [json.loads(f.read_text()) for f in sorted(d.glob("gen_*.json"))]
        diags += [json.loads(f.read_text()) for f in sorted(d.glob("diag_*.json"))]
    recs = [r for r in recs if "round" in r and len(r["steps"]) > 2]
    by = defaultdict(list)
    for r in recs:
        by[r["frames"], r["arm"]].append(r)
    for frames in sorted({f for f, _ in by}):
        print(f"\n## {frames} frames\n\n| arm | warm clips | ms/step | denoising s | wall s |\n|---|---|---|---|---|")
        for arm in ORDER:
            warm = [r for r in by.get((frames, arm), []) if not r["cold"]]
            if warm:
                den = st.mean(r["sections"]["denoising"] for r in warm)
                wall = st.mean(r["wall_s"] for r in warm)
                print(f"| {arm} | {len(warm)} | {st.median(map(step_ms, warm)):.1f} | {den:.2f} | {wall:.2f} |")
        print("\n| arm vs ref | pairs | ms/step change (se) | denoising s | wall s (se) | wall split: steps, first forward, other sections, rest | verdict |\n|---|---|---|---|---|---|---|")
        for arm in ORDER[1:]:
            ref = {(r["job"], r["round"], case_of(r), r["seed"]): r for r in by.get((frames, REF[arm]), []) if not r["cold"]}
            pairs = [(ref[k], r) for r in by.get((frames, arm), []) if not r["cold"] for k in [(r["job"], r["round"], case_of(r), r["seed"])] if k in ref]
            if not pairs:
                continue
            ms, se = mean_se([step_ms(b) - step_ms(a) for a, b in pairs])
            den = st.mean(b["sections"]["denoising"] - a["sections"]["denoising"] for a, b in pairs)
            wall, wse = mean_se([b["wall_s"] - a["wall_s"] for a, b in pairs])
            steps = st.mean(sum(b["steps"][1:]) - sum(a["steps"][1:]) for a, b in pairs)
            first = st.mean(b["steps"][0] - a["steps"][0] for a, b in pairs)
            names = sorted({n for a, b in pairs for n in a["sections"]} - {"denoising"})
            other = sum(st.mean(b["sections"].get(n, 0) - a["sections"].get(n, 0) for a, b in pairs) for n in names)
            rest = wall - steps - first - other
            verdict = ("keep" if -ms >= KEEP_MS else "shelve (under 38 ms/step)") if frames == 243 else "-"
            print(f"| {arm} vs {REF[arm]} | {len(pairs)} | {ms:+.1f} ({se:.1f}) | {den:+.3f} | {wall:+.3f} ({wse:.3f}) | {steps:+.3f}, {first:+.3f}, {other:+.3f}, {rest:+.3f} | {verdict} |")
    for d in diags:
        g = d["gen"]
        print(f"\n## per-op ms/step, {g['arm']} at {g['frames']} frames (diag clip, timers on: slower than a plain clip)\n\n| op | calls | ms/step |\n|---|---|---|")
        for op, v in sorted(d["ops"].items(), key=lambda kv: -kv[1]["ms_per_step"]):
            print(f"| {op} | {v['calls']} | {v['ms_per_step']:.1f} |")
        print(f"| all listed | | {sum(v['ms_per_step'] for v in d['ops'].values()):.1f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
