# t707 extra check (CPU only, blx04): reference-free motion and sharpness per clip, both arms, seeds 0-4.
# VBench's dynamic_degree is a 0/1 threshold per clip, so one flipped clip moves a 10-clip mean by 0.1. This gives
# continuous figures for the same question: mean absolute luma change between frames (motion, at 336x192) and the
# variance of the Laplacian (sharpness, full size, every 8th frame). Same rule as vbsum707.py.
import itertools, json, math, sys
from pathlib import Path
import cv2, numpy as np

ROOTS = {0: "/home/smarton/fasth3/data/t702/cmp/videos", 1: "/home/smarton/fasth3/data/t702/cmp/videos",
         2: "/home/smarton/fasth3/data/t702/cmp/videos", 3: "/home/smarton/fasth3/data/t707/cmp/videos",
         4: "/home/smarton/fasth3/data/t707/cmp/videos"}
OUT = Path("/home/smarton/fasth3/data/t707/cmp")


def figures(path):
    cap = cv2.VideoCapture(str(path))
    prev, motion, sharp, i = None, [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(y, (336, 192), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            motion.append(float(np.abs(small - prev).mean()))
        prev = small
        if i % 8 == 0:
            sharp.append(float(cv2.Laplacian(y, cv2.CV_64F).var()))
        i += 1
    assert i > 100, f"{path}: only {i} frames"
    return {"frames": i, "motion": float(np.mean(motion)), "sharpness": float(np.mean(sharp))}


def main():
    cv2.setNumThreads(4)
    per = {}
    for mode, case, seed, arm in itertools.product(("t2v", "fl2v"), ("ex1", "ex2"), range(5), ("hifi2", "lofi")):
        per[f"{mode}_{case}_s{seed}_{arm}"] = figures(Path(ROOTS[seed]) / arm / f"{mode}_{case}_s{seed}.mp4")
    lines = ["t707 motion and sharpness without a reference: lofi against hifi2, seeds 0-4 (10 clips per arm and mode)",
             f"{'mode':5} {'figure':10} {'hifi2':>9} {'lofi':>9} {'gap':>9} {'seed sd':>8} {'gap se':>8}  verdict"]
    stats = {}
    for mode in ("t2v", "fl2v"):
        for fig in ("motion", "sharpness"):
            h, l, dev = [], [], []
            for case in ("ex1", "ex2"):
                hs = [per[f"{mode}_{case}_s{s}_hifi2"][fig] for s in range(5)]
                ls = [per[f"{mode}_{case}_s{s}_lofi"][fig] for s in range(5)]
                h += hs; l += ls
                dev += [x - np.mean(hs) for x in hs]
            gaps = np.array(l) - np.array(h)
            sd = math.sqrt(sum(d * d for d in dev) / (len(dev) - 2))  # pooled within case
            gap, se = float(gaps.mean()), float(gaps.std(ddof=1) / math.sqrt(len(gaps)))
            verdict = "within spread" if abs(gap) <= sd else ("differs" if abs(gap) > 2 * se else "outside spread, not significant")
            stats[f"{mode}_{fig}"] = {"hifi2": float(np.mean(h)), "lofi": float(np.mean(l)), "gap": gap, "seed_sd": sd, "gap_se": se}
            lines.append(f"{mode:5} {fig:10} {np.mean(h):9.3f} {np.mean(l):9.3f} {gap:+9.3f} {sd:8.3f} {se:8.3f}  {verdict}")
    lines.append("")
    lines.append("per clip (hifi2 -> lofi): motion, sharpness")
    for mode, case, seed in itertools.product(("t2v", "fl2v"), ("ex1", "ex2"), range(5)):
        a, b = per[f"{mode}_{case}_s{seed}_hifi2"], per[f"{mode}_{case}_s{seed}_lofi"]
        lines.append(f"  {mode}_{case}_s{seed}: {a['motion']:.3f}->{b['motion']:.3f}  {a['sharpness']:.1f}->{b['sharpness']:.1f}")
    (OUT / "motion.txt").write_text("\n".join(lines) + "\n")
    (OUT / "motion.json").write_text(json.dumps({"per_clip": per, "stats": stats}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
