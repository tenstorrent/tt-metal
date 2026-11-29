"""t940: two numbers behind the look at a camera-motion folder (clips <label>_off.mp4 and <label>_default.mp4).
  sharp <label>: mean gradient length of the luma (8-bit levels a px, every 4th frame, full size) per arm and per
      third of the clip, default over off. Under 1 = the default arm is softer.
  cliff <label>: how far each arm's own static-background mask (t990/bgstab.py, step 2) is from its thresholds: the
      share of the frame passing each step, and passing the last one at looser shares of the pairs.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t940/look940.py <out folder> [--cliff LABEL ...]
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t990"))
import bgstab  # noqa: E402


def sharp(path):
    cap, out, n = cv2.VideoCapture(path), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if n % 4 == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            out.append(float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean()) / 8)
        n += 1
    cap.release()
    return np.array(out)


def cliff(path):
    an = bgstab.analyze(path)
    f1 = (bgstab.camera(an)["res"] < bgstab.FG1).mean(0)
    m1 = f1 >= bgstab.FRAC1
    f2 = (bgstab.camera(an, m1)["res"] < bgstab.FG2).mean(0)
    tex = an["tex"].mean(0) > 0.5
    return {"step1": round(float(m1.mean()), 3), "step2": round(float((f2 >= bgstab.FRAC2).mean()), 3),
            "step2_at_0.6": round(float((f2 >= 0.6).mean()), 3), "step2_at_0.5": round(float((f2 >= 0.5).mean()), 3),
            "pairs_under_1px_median": round(float(np.median(f2[tex])), 3),
            "mask": round(float(bgstab.bg_mask(an).mean()), 3)}


def main():
    out, rest = sys.argv[1], sys.argv[2:]
    labels = rest[rest.index("--cliff") + 1:] if "--cliff" in rest else []
    ratios = []
    for off in sorted(glob.glob(f"{out}/*_off.mp4")):
        lab = os.path.basename(off)[:-8]
        a, b = sharp(off), sharp(f"{out}/{lab}_default.mp4")
        n = min(len(a), len(b))
        a, b, t = a[:n], b[:n], n // 3
        ratios.append(b.mean() / a.mean())
        thirds = " ".join(f"{b[i:j].mean() / a[i:j].mean():.3f}" for i, j in ((0, t), (t, 2 * t), (2 * t, n)))
        print(f"sharp {lab}: off {a.mean():.3f} default {b.mean():.3f} ratio {ratios[-1]:.3f} thirds {thirds} "
              f"frames lower {int((b < a).sum())} of {n}", flush=True)
    print(f"sharp mean ratio {np.mean(ratios):.3f} over {len(ratios)} pairs")
    for lab in labels:
        for arm in ("off", "default"):
            print(f"cliff {lab} {arm}: {cliff(f'{out}/{lab}_{arm}.mp4')}", flush=True)


main()
