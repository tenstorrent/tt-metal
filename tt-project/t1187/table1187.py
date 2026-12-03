#!/usr/bin/env python3
"""Task 1187: TABLE.txt of the output folder, from the two seed tables measure1187.py wrote, the
VBench lines fasth3-score printed and the background-stability rows. Run again after new clips."""
import glob
import json
import os
import sys

OUT = "/home/smarton/fasth3/private/sulphur3/full-default"
DATA = "/home/smarton/fasth3/data/t1187"


def vbench():
    rows = []
    for path in sorted(glob.glob(f"{DATA}/vb/*.log")):
        last = None
        with open(path) as f:
            for line in f:
                if line.startswith("VB "):
                    last = json.loads(line[3:])
        if last:
            tag = last["tag"].replace("t1187-s3-ex4s-10-f49-", "")
            rows.append((tag, last.get("subject_consistency"), last.get("background_consistency"), last.get("imaging_quality")))
    return rows


def background():
    rows = []
    path = f"{DATA}/bg/rows.jsonl"
    if os.path.exists(path):
        seen = {}
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                seen[r["label"]] = r
        for label in sorted(seen):
            r = seen[label]
            ref, arm = r.get("dense") or {}, r.get("arm") or {}
            if ref.get("swim_mean") and arm.get("swim_mean"):
                rows.append((label, arm["swim_mean"], ref["swim_mean"], arm["swim_mean"] / ref["swim_mean"], arm.get("cam_px")))
    return rows


def main():
    parts = []
    for seed in (44, 42):
        with open(f"{OUT}/TABLE-s{seed}.txt") as f:
            parts.append(f.read().rstrip("\n"))
    v = ["VBench (fasth3-score; subject, background, imaging quality). Reported beside the rule, not a line of it.", ""]
    v.append(f"{'clip':<12}{'subject':>9}{'backgr.':>9}{'imaging':>9}")
    for tag, s, b, i in vbench():
        v.append(f"{tag:<12}{s:>9.4f}{b:>9.4f}{i:>9.4f}")
    parts.append("\n".join(v))
    g = ["Background stability (mean drift of still background, pixels a frame; arm, its reference, the ratio; camera motion).",
         "Seed 44 clips hold a scene cut, so the number mixes two scenes; on seed 42 the camera moves. Reported, not a line of the rule.", ""]
    g.append(f"{'pair':<22}{'arm':>8}{'ref.':>8}{'ratio':>7}{'camera':>8}")
    for label, a, r, q, cam in background():
        g.append(f"{label:<22}{a:>8.4f}{r:>8.4f}{q:>7.3f}{cam if cam is not None else '':>8}")
    parts.append("\n".join(g))
    tmp = f"{OUT}/.TABLE.txt.tmp"
    with open(tmp, "w") as f:
        f.write(("\n\n" + "=" * 100 + "\n\n").join(parts) + "\n")
    os.replace(tmp, f"{OUT}/TABLE.txt")
    print(f"wrote {OUT}/TABLE.txt")


if __name__ == "__main__":
    sys.exit(main())
