#!/usr/bin/env python3
"""t1048: where does a clip's 3-frame cadence sit? Per clip, on the whole frame: the amount of pixel-size detail
(gray minus its 3x3 mean, RMS) of every frame folded by frame index mod 3, its change from frame t to t+1 folded
by t mod 3, and how many transitions are weak (under 0.8 x the local 9-transition median) with their t mod 3.
A clip given as yuv:WxH:path is read as raw yuv420p frames (our lossless frames, no encoder).
  cadence_frames1048.py OUT.jsonl label=clip ...   (run with python -I; clips are data, read through ffmpeg)"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cadence1048 import detail, frames


def load(spec):
    if spec.startswith("yuv:"):
        _, size, path = spec.split(":", 2)
        w, h = (int(x) for x in size.split("x"))
        n = os.path.getsize(path) // (w * h * 3 // 2)
        m = np.memmap(path, np.uint8, "r")
        return [np.array(m[i * (w * h * 3 // 2):i * (w * h * 3 // 2) + w * h]).reshape(h, w) for i in range(n)]
    return frames(spec)


def main():
    out = sys.argv[1]
    for spec in sys.argv[2:]:
        label, path = spec.split("=", 1)
        f = load(path)
        amt, chg, prev = [], [], None
        for g in f:
            cur = detail(g)
            amt.append(float(np.sqrt((cur ** 2).mean())))
            if prev is not None:
                chg.append(float(np.sqrt(((cur - prev) ** 2).mean())))
            prev = cur
        amt, chg = np.array(amt), np.array(chg)
        med = np.array([np.median(chg[max(0, t - 4):t + 5]) for t in range(len(chg))])
        weak = [t for t in range(len(chg)) if chg[t] < 0.8 * med[t]]
        row = {"label": label, "clip": path, "frames": len(f),
               "amount_by_frame_mod3": [round(float(amt[k::3].mean()), 3) for k in range(3)],
               "change_by_t_mod3": [round(float(chg[k::3].mean()), 3) for k in range(3)],
               "weak_over_strong": round(float(min(chg[k::3].mean() for k in range(3)) / max(chg[k::3].mean() for k in range(3))), 3),
               "weak": len(weak), "weak_by_t_mod3": [sum(1 for t in weak if t % 3 == k) for k in range(3)],
               "change_mean": round(float(chg.mean()), 3), "amount_mean": round(float(amt.mean()), 3)}
        print(json.dumps(row), flush=True)
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
