"""t1356: how far each one-pass 896x512 clip has moved from its first frame, first latent held (sh) against switch N (sn).

Correlation of the grey frame (224x128) with the clip's own frame 0, at frames 24 / 120 / 239, seeds 42..51.
A higher value means the scene stayed closer to the start picture (less camera or subject motion).
Usage (CPU only): harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1356/motion_late.py
"""
import cv2
import numpy as np

X = "/home/smarton/fasth3/private/head-dip-rate/input"
FR = (24, 120, 239)
SEEDS = range(42, 52)
OUT = X + "/rows/smallpass-motion.txt"


def grey(path, frames):
    cap, out = cv2.VideoCapture(path), {}
    n = 0
    while n <= max(frames):
        ok, img = cap.read()
        if not ok:
            break
        if n in frames:
            out[n] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
        n += 1
    cap.release()
    return out


def main():
    c = {}
    for a in ("sh", "sn"):
        for s in SEEDS:
            g = grey(f"{X}/clips/v1t-ex4s-10-f8-{a}-s{s}.mp4", (0,) + FR)
            c[(a, s)] = {f: float(np.corrcoef(g[0].ravel(), g[f].ravel())[0, 1]) for f in FR if f in g}
    L = ["smallpass-motion: correlation with the clip's own frame 0 (grey, 224x128), one pass of 8 Euler forwards at 896x512,",
         "first latent held (sh) against switch N (sn), seeds 42..51; higher = the scene stayed closer to the start picture"]
    for f in FR:
        h = [c[("sh", s)].get(f, float("nan")) for s in SEEDS]
        n = [c[("sn", s)].get(f, float("nan")) for s in SEEDS]
        L.append(f"f{f}: sh mean {np.mean(h):.3f} | sn mean {np.mean(n):.3f} | sh higher on {sum(x > y for x, y in zip(h, n))} of 10 seeds;"
                 f" per seed sh {' '.join(f'{x:.2f}' for x in h)} | sn {' '.join(f'{x:.2f}' for x in n)}")
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
