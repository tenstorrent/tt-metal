#!/usr/bin/env python3
"""t932: the VBench rule for a step-cache cell's camera-motion pairs, fixed at 19:20 PST 11-28 before any of the
10 s text camera rows existed. Usage: gate932.py VB_DIR OFF_SUFFIX ARM_SUFFIX (logs VB_DIR/<clip>_<suffix>.log,
each with one `VB {json}` line). Prints one row per pair, the mean deltas (arm - off) and a last line
`GATE PASS|FAIL|BORDERLINE <why>`. Exit 0 pass, 3 fail, 4 borderline (a run judges it), 2 rows missing.

Scale it sits on (imaging_quality, mean paired delta on camera clips): Mystic Full failed at -0.023 (10 s text,
lower on all five clips, one visibly doubled figure) and at -0.012 (6 s image, a doubled sign), and passed at
-0.002 (t940 VERDICT.txt). This cell's still-prompt rows were +0.001.
"""
import glob
import json
import os
import sys

DIMS = ("imaging_quality", "subject_consistency", "background_consistency")


def row(path):
    for line in open(path):
        if line.startswith("VB "):
            return json.loads(line[3:])
    return None


def main(vb_dir, off, arm):
    pairs = []
    for off_log in sorted(glob.glob(os.path.join(vb_dir, f"*_{off}.log"))):
        clip = os.path.basename(off_log)[: -len(f"_{off}.log")]
        a, b = row(off_log), row(os.path.join(vb_dir, f"{clip}_{arm}.log")) if os.path.exists(
            os.path.join(vb_dir, f"{clip}_{arm}.log")
        ) else None
        if not a or not b or any(d not in a or d not in b for d in DIMS):
            print(f"GATE MISSING {clip}: no VB row with {', '.join(DIMS)} in both arms")
            return 2
        pairs.append((clip, a, b))
    if len(pairs) < 5:
        print(f"GATE MISSING: {len(pairs)} pairs in {vb_dir}, 5 needed")
        return 2
    mean = {}
    for d in DIMS:
        mean[d] = sum(b[d] - a[d] for _, a, b in pairs) / len(pairs)
    for clip, a, b in pairs:
        print(clip, *(f"{d.split('_')[0]} {a[d]:.4f} -> {b[d]:.4f} ({b[d] - a[d]:+.4f})" for d in DIMS))
    off_mean = {d: sum(a[d] for _, a, _ in pairs) / len(pairs) for d in DIMS}
    print("MEAN", *(f"{d.split('_')[0]} {off_mean[d]:.4f} -> {off_mean[d] + mean[d]:.4f} ({mean[d]:+.4f})" for d in DIMS))
    img = [b["imaging_quality"] - a["imaging_quality"] for _, a, b in pairs]
    lower = sum(1 for x in img if x < 0)
    cons = min(mean["subject_consistency"], mean["background_consistency"])
    print(f"imaging lower on {lower} of {len(img)} pairs, worst pair {min(img):+.4f}")
    if mean["imaging_quality"] <= -0.010:
        why, rc = "mean imaging delta at or under -0.010", 3
    elif mean["imaging_quality"] < -0.005 and lower == len(img):
        why, rc = "mean imaging delta under -0.005 and lower on every pair", 3
    elif cons < -0.010:
        why, rc = "subject or background consistency mean delta under -0.010", 3
    elif mean["imaging_quality"] >= -0.005 and min(img) >= -0.03 and cons >= -0.005:
        why, rc = "mean imaging delta at or over -0.005, no pair under -0.03, consistency at or over -0.005", 0
    else:
        why, rc = "between the pass and fail bounds", 4
    print("GATE", {0: "PASS", 3: "FAIL", 4: "BORDERLINE"}[rc], why)
    return rc


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
