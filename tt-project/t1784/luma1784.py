#!/usr/bin/env python3
"""luma1784.py FIRST LAST CLIP...: per clip the mean stored Y (limited range, the Y plane of the mp4 as the job wrote it, the
same number as ffmpeg signalstats YAVG) at frames 0, 8, 24, 120 and the last frame, and R3 of task 1543's rule: y(f) - E,
E = (y(0) + y(last)) / 2. The pictures' luma is their BT.601 gray rescaled to limited range, after the pipeline's cover fit.
One JSON line per clip."""
import json, sys
import av, cv2, numpy as np

FR = (0, 8, 24, 120)


def pic_y(path, w, h):
    img = cv2.imread(path)
    k = max(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    g = cv2.cvtColor(r[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float((16 + g * 219 / 255).mean())


def main():
    first, last, clips = sys.argv[1], sys.argv[2], sys.argv[3:]
    for c in clips:
        with av.open(c) as ct:
            ys = [float(f.to_ndarray(format="gray").mean()) for f in ct.decode(video=0)]
            h, w = ct.streams.video[0].height, ct.streams.video[0].width
        n = len(ys)
        e = (ys[0] + ys[-1]) / 2
        row = {"clip": c, "frames": n, "y": {str(i): round(ys[i], 2) for i in FR + (n - 1,)}, "E": round(e, 2),
               "R3": {str(i): round(ys[i] - e, 2) for i in FR[1:]},
               "min_mid_minus_E": round(min(ys[8:n - 8]) - e, 2),
               "pic_first": round(pic_y(first, w, h), 2), "pic_last": round(pic_y(last, w, h), 2)}
        print(json.dumps(row), flush=True)


main()
