#!/usr/bin/env python3
"""Hard-cut scan of a clip, by the rule the serving project's monitor uses (read from its clip_quality.py, not imported):
every frame grey at 96 px wide; a step is the mean absolute luma difference to the frame before; a hard cut is a step
of at least 8 grey levels that is also at least 8 times the median step of its neighbourhood (4 to 12 steps away).
Prints one JSON row per clip: frames, the largest step with its frame, the cuts, the steps of frames 160-170 and the
mean luma there. Usage: cutscan.py [--around N] clip.mp4 ..."""
import json, statistics, subprocess, sys

CUT_W, CUT_MIN, CUT_RATIO, CUT_NEAR, CUT_FAR = 96, 8.0, 8.0, 3, 12


def frames(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    sh = max(2, int(round(h * CUT_W / w / 2)) * 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=%d:%d,format=gray" % (CUT_W, sh),
                          "-f", "rawvideo", "-"], capture_output=True).stdout
    n = CUT_W * sh
    return [raw[i:i + n] for i in range(0, len(raw) - n + 1, n)]


def scan(path, around=165):
    fs = frames(path)
    steps = [sum(abs(a - b) for a, b in zip(x, y)) / float(len(y)) for x, y in zip(fs, fs[1:])]
    luma = [sum(f) / float(len(f)) for f in fs]
    cuts, best = [], (0, 0.0, None)
    for i, d in enumerate(steps):
        near = [steps[j] for j in range(max(0, i - CUT_FAR), min(len(steps), i + CUT_FAR + 1)) if abs(j - i) > CUT_NEAR]
        med = statistics.median(near) if near else 0
        r = round(d / med, 1) if med else None
        if d > best[1]:
            best = (i + 1, round(d, 2), r)
        if d >= CUT_MIN and (not med or d >= CUT_RATIO * med):
            cuts.append((i + 1, round(d, 1), r))
    lo, hi = max(1, around - 5), min(len(fs) - 1, around + 5)
    return {"clip": path, "frames": len(fs), "largest_step": best, "median_step": round(statistics.median(steps), 2),
            "cuts": cuts, "steps_%d_%d" % (lo, hi): [round(steps[i - 1], 2) for i in range(lo, hi + 1)],
            "luma_%d_%d" % (lo, hi): [round(luma[i], 1) for i in range(lo, hi + 1)]}


if __name__ == "__main__":
    a = sys.argv[1:]
    around = 165
    if a and a[0] == "--around":
        around, a = int(a[1]), a[2:]
    for p in a:
        try:
            print(json.dumps(scan(p, around)), flush=True)
        except Exception as e:  # an unreadable clip is a row, not a stop
            print(json.dumps({"clip": p, "error": repr(e)}), flush=True)
