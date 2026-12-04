"""Task 1304: how much the last 3 frame pairs of a lossless clip move beside the 12 pairs before them.

ratio = mean luma step of the last 3 pairs / mean luma step of the 12 pairs that end 4 pairs before the clip's
end (task 1303's measure, tt-project/t1303/yuv_phase.py:20: st[-3:].mean() / st[-16:-4].mean()).
Part 1: task 1303's stored steps of our lossless clips (yuv_steps.jsonl), one pass and two-pass apart.
Part 2: lossless clips given as label=file (any container ffmpeg decodes without loss), e.g. a clip the
authors' code made on CPU and its device twin. Nothing is rendered.
Usage: python -I end_ratio.py <yuv_steps.jsonl> <out.jsonl> [label=clip:WxH ...]
"""
import json
import subprocess
import sys

import numpy as np


def ratio(st):
    st = np.asarray(st)
    return float(st[-3:].mean() / st[-16:-4].mean())


def arm_of(row):
    name = row["file"].rsplit("/", 1)[-1]
    return "two-pass" if ("-2p-" in name or "-2e-" in name) else "one pass"


out = open(sys.argv[2], "w")
seen, arms = set(), {"one pass": [], "two-pass": []}
for line in open(sys.argv[1]):
    r = json.loads(line)
    key = (r["frames"], tuple(round(x, 4) for x in r["last4"]), round(r["median"], 4))
    if key in seen:  # the same frames kept by two tasks
        continue
    seen.add(key)
    row = {"part": "ours", "label": r["label"], "file": r["file"], "arm": arm_of(r), "frames": r["frames"],
           "ratio": ratio(r["steps"])}
    arms[row["arm"]].append(row["ratio"])
    out.write(json.dumps(row) + "\n")
for arm, v in arms.items():
    print(f"{arm}: {len(v)} clips, median {np.median(v):.2f}, lowest {min(v):.2f}, highest {max(v):.2f}, "
          f"under 1: {sum(x < 1 for x in v)}")
allv = arms["one pass"] + arms["two-pass"]
print(f"all: {len(allv)} clips, median {np.median(allv):.2f}")

for arg in sys.argv[3:]:
    label, rest = arg.split("=", 1)
    path, size = rest.rsplit(":", 1)
    w, h = (int(x) for x in size.split("x"))
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                           stdout=subprocess.PIPE)
    prev, steps = None, []
    while True:
        buf = dec.stdout.read(w * h)
        if len(buf) < w * h:
            break
        cur = np.frombuffer(buf, np.uint8).astype(np.int16)
        if prev is not None:
            steps.append(float(np.abs(cur - prev).mean()))
        prev = cur
    dec.wait()
    row = {"part": "pair", "label": label, "file": path, "frames": len(steps) + 1, "ratio": ratio(steps),
           "median": float(np.median(steps)), "last4": steps[-4:], "steps": steps}
    out.write(json.dumps(row) + "\n")
    print(f"{label}: {row['frames']} frames, last 4 steps " + " ".join(f"{x:.3f}" for x in steps[-4:])
          + f", median {row['median']:.3f}, ratio {row['ratio']:.2f}")
