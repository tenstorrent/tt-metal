"""Task 1303: luma step of the last frame pairs of each clip beside the clip's median step.

Reads mp4 exports (x264, yuv420p): each clip is decoded by ffmpeg to one raw 8-bit luma file under
the data folder, measured and removed. Rule, written in the task's spec before any clip was read:
'frozen' = a luma step between two of the last frames under a tenth of the clip's median step.
Usage: python -I tail_frames.py <list.tsv> <data folder> <out.jsonl>
A list line: <clip.mp4> TAB <shape> TAB <model> TAB <seed> TAB <arm> TAB <source folder label>
"""
import json
import os
import subprocess
import sys

import numpy as np

LAST = 4  # frame pairs at the end of the clip the rule reads
KEEP = 12  # step values kept per clip for the notes (the last KEEP pairs)


def probe(clip):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,codec_name,pix_fmt", "-of", "json", clip],
        check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_frames"]), s["codec_name"], s["pix_fmt"]


def steps_of(clip, raw):
    w, h, n, codec, pix = probe(clip)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", clip, "-map", "0:v:0",
                    "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", raw], check=True)
    size = os.path.getsize(raw)
    frames = size // (w * h)
    assert frames * w * h == size, (clip, size, w, h)
    mm = np.memmap(raw, dtype=np.uint8, mode="r", shape=(frames, h, w))
    steps = []
    prev = mm[0].astype(np.int16)
    for i in range(1, frames):
        cur = mm[i].astype(np.int16)
        steps.append(float(np.abs(cur - prev).mean()))
        prev = cur
    # how far the last frames are from the frame LAST pairs before the end (a hold shows as ~0)
    del mm
    os.remove(raw)
    return {"w": w, "h": h, "frames": frames, "nb_frames": n, "codec": codec, "pix_fmt": pix, "steps": steps}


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
        raw = os.path.join(data, "frames", os.path.basename(clip) + ".gray")
        r = steps_of(clip, raw)
        st = np.array(r.pop("steps"))
        med = float(np.median(st))
        last = [float(x) for x in st[-LAST:]]
        row = {"clip": clip, "shape": shape, "model": model, "seed": seed, "arm": arm, "src": src, **r,
               "median": med, "last4": last, "last_keep": [float(x) for x in st[-KEEP:]],
               "frozen_pairs": [int(len(st) - LAST + i) for i, x in enumerate(last) if x < 0.1 * med],
               "frozen": bool(any(x < 0.1 * med for x in last)),
               # pairs anywhere else in the clip under the same bar (a still scene would show them too)
               "under_bar_elsewhere": int((st[:-LAST] < 0.1 * med).sum()),
               "min_elsewhere": float(st[:-LAST].min())}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("done", os.path.basename(clip), r["frames"], "frozen" if row["frozen"] else "-", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
