#!/usr/bin/env python3
"""step1553.py: where does a pan step further than its neighbours? (task 1553, after step1525.py / camcheck1525.py)
Per clip: the global shift of each frame against the one before, by two methods (phase correlation on luma under a
Hanning window, and a centre patch found again by normalised template matching), then the frames whose step is over
1.6x the median of the 12 steps either side ("long"), under 0.4x ("short"), and the period and phase of the long ones.
A clip is raw I420 (name ends .yuv, size from --size, default 1344x768) or anything ffmpeg reads (frames passed through
one for one, no rate conversion; the stream's own timestamps are also read and checked for even spacing).
  step1553.py <out.json> [--size WxH] <label>=<clip> ...
"""
import json
import subprocess
import sys

import cv2
import numpy as np


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames:frame=best_effort_timestamp_time", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    pts = [float(f["best_effort_timestamp_time"]) for f in j.get("frames", []) if "best_effort_timestamp_time" in f]
    return int(s["width"]), int(s["height"]), s.get("r_frame_rate"), s.get("avg_frame_rate"), pts


def lumas(path, w, h):
    if path.endswith(".yuv"):
        n = w * h * 3 // 2
        with open(path, "rb") as f:
            while True:
                b = f.read(n)
                if len(b) < n:
                    return
                yield np.frombuffer(b, np.uint8, w * h).reshape(h, w)
    else:
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-vsync", "passthrough",
                              "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
        while True:
            b = p.stdout.read(w * h)
            if len(b) < w * h:
                p.wait()
                return
            yield np.frombuffer(b, np.uint8).reshape(h, w)


def series(path, w, h, crop=None):
    """crop=(x0, x1): only these columns of each frame (one half of a side-by-side video)."""
    if crop:
        cw = crop[1] - crop[0]
    else:
        cw = w
    win = cv2.createHanningWindow((cw, h), cv2.CV_32F)
    s = max(64, min(cw, h) * 5 // 12 // 2 * 2)  # centre patch side (320 at 1344x768)
    mx, my = max(16, cw // 14), max(8, h // 24)  # search margin (96, 32 at 1344x768)
    y0, x0 = (h - s) // 2, (cw - s) // 2
    prev, pc, tm, n = None, [], [], 0
    for fr in lumas(path, w, h):
        if crop:
            fr = fr[:, crop[0]:crop[1]]
        n += 1
        if prev is not None:
            (sx, sy), r = cv2.phaseCorrelate(prev.astype(np.float32), fr.astype(np.float32), win)
            pc.append((round(float(sx), 3), round(float(sy), 3), round(float(r), 3)))
            res = cv2.matchTemplate(np.ascontiguousarray(fr[y0 - my:y0 + s + my, x0 - mx:x0 + s + mx]),
                                    np.ascontiguousarray(prev[y0:y0 + s, x0:x0 + s]), cv2.TM_CCOEFF_NORMED)
            _, sc, _, loc = cv2.minMaxLoc(res)
            tm.append((loc[0] - mx, loc[1] - my, round(float(sc), 3)))
        prev = fr
    return n, pc, tm


def odd(steps, lo=0.4, hi=1.6, half=12, floor=1.0):
    """Frames t (the step from t-1 to t) whose size is over hi x, or under lo x, the median of its neighbours."""
    mag = np.hypot([s[0] for s in steps], [s[1] for s in steps])
    long_, short = [], []
    for i, m in enumerate(mag):
        nb = np.concatenate([mag[max(0, i - half):i], mag[i + 1:i + 1 + half]])
        med = float(np.median(nb)) if len(nb) else 0.0
        if med < floor:
            continue
        if m > hi * med:
            long_.append((i + 1, round(float(m / med), 2)))
        elif m < lo * med:
            short.append((i + 1, round(float(m / med), 2)))
    return long_, short, float(np.median(mag)) if len(mag) else 0.0


def main():
    args = sys.argv[1:]
    out = args.pop(0)
    size = (1344, 768)
    rows = {}
    while args:
        a = args.pop(0)
        if a == "--size":
            size = tuple(int(v) for v in args.pop(0).split("x"))
            continue
        label, path = a.split("=", 1)
        crop = None
        if "@" in path:  # clip@left or clip@right: one half of a side-by-side video
            path, side = path.rsplit("@", 1)
        else:
            side = None
        if path.endswith(".yuv"):
            w, h = size
            meta = {"container": "raw I420"}
        else:
            w, h, rfr, afr, pts = probe(path)
            gaps = np.diff(pts) if len(pts) > 1 else np.zeros(0)
            meta = {"r_frame_rate": rfr, "avg_frame_rate": afr, "pts_frames": len(pts),
                    "pts_gap_min": round(float(gaps.min()), 5) if len(gaps) else None,
                    "pts_gap_max": round(float(gaps.max()), 5) if len(gaps) else None}
        if side:
            crop = (0, w // 2) if side == "left" else (w // 2, w)
        n, pc, tm = series(path, w, h, crop)
        row = {"path": path, "side": side, "size": [w, h], "frames": n, **meta, "pc": pc, "tm": tm}
        line = [label, "frames %d" % n] + ["%s %s" % kv for kv in meta.items()]
        for name, steps in (("pc", pc), ("tm", tm)):
            long_, short, med = odd(steps)
            fr = [t for t, _ in long_]
            row[name + "_long"], row[name + "_short"], row[name + "_median"] = long_, short, round(med, 2)
            line.append("| %s median step %.2f px; long at %s ratios %s gaps %s mod24 %s; short at %s" % (
                name, med, fr, [r for _, r in long_], list(np.diff(fr)) if len(fr) > 1 else [],
                sorted(set(t % 24 for t in fr)), [t for t, _ in short]))
        rows[label] = row
        print(" ".join(str(v) for v in line), flush=True)
        json.dump(rows, open(out, "w"))


main()
