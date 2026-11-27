#!/usr/bin/env python3
"""t769 timing tables. sum769.py <base arm> <arm>...  reads /home/smarton/fasth3/data/t769/out_<arm>_f<frames>/
gen_<mode>_<case>_s<seed>.json (test_t769_drive.py) and prints, per clip length and mode, ms per step (median of a
clip's steps after the first, which carries the preamble; then the median over clips) and the e2e wall, with each
arm's gap to the base arm over the clips both have. Then the cross-chip matmul time per op from each diag.json."""
import json
import statistics
import sys
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t769")


def clips(arm, frames, mode):
    out = {}
    for path in sorted((R / f"out_{arm}_f{frames}").glob(f"gen_{mode}_*.json")):
        rec = json.loads(path.read_text())
        out[path.stem] = (statistics.median(rec["steps"][1:]) * 1e3, rec["wall_s"])
    return out


def main(arms):
    base = arms[0]
    print("| clip | mode | arm | clips | ms/step | e2e s | step gap ms | e2e gap s |\n|---|---|---|---|---|---|---|---|")
    for frames, label in ((243, "10 s"), (158, "6 s")):
        for mode in ("t2v", "fl2v"):
            ref = clips(base, frames, mode)
            for arm in arms:
                got = clips(arm, frames, mode)
                if not got:
                    continue
                both = sorted(set(got) & set(ref))
                gap = ["-", "-"]
                if arm != base and both:
                    gap = [
                        f"{statistics.median(got[k][i] for k in both) - statistics.median(ref[k][i] for k in both):+.{d}f}"
                        for i, d in ((0, 0), (1, 2))
                    ]
                step, wall = (statistics.median(v[i] for v in got.values()) for i in (0, 1))
                print(f"| {label} | {mode} | {arm} | {len(got)} | {step:.0f} | {wall:.2f} | {gap[0]} | {gap[1]} |")
    for arm in arms:
        for path in sorted(R.glob(f"out_{arm}_f*_diag/diag.json")):
            ops = json.loads(path.read_text())["ops"]
            print(f"\n{path.parent.name}: cross-chip matmul ms per step, by op (sync before and after each call)")
            for name, rec in sorted(ops.items(), key=lambda kv: -kv[1]["ms_per_step"]):
                print(f"  {name:28s} {rec['ms_per_step']:8.1f}  ({rec['calls']} calls)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["base"])
