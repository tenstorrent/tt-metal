"""Task 1303: every luma step of each clip, kept whole, to look for the 17-frame decode seams.

Same read as tail_frames.py (mp4 exports, ffmpeg gray, mean absolute difference of consecutive frames).
Usage: python -I full_steps.py <list.tsv> <data folder> <out.jsonl>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tail_frames import steps_of  # noqa: E402


def main():
    lst, data, out = sys.argv[1:4]
    os.makedirs(os.path.join(data, "frames"), exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {json.loads(line)["clip"] for line in f if line.strip()}
    with open(lst) as f:
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip() and not line.startswith("#")]
    for clip, shape, model, seed, arm, src in rows:
        if clip in done:
            continue
        raw = os.path.join(data, "frames", os.path.basename(clip) + ".full.gray")
        r = steps_of(clip, raw)
        row = {"clip": clip, "shape": shape, "model": model, "seed": seed, "arm": arm, "src": src,
               "frames": r["frames"], "steps": [round(x, 4) for x in r["steps"]]}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("done", os.path.basename(clip), r["frames"], flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
