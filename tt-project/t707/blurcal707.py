# t707 scale for motion707.py's sharpness gap (CPU only, blx04): how much Gaussian blur of the hifi2 clips lowers the
# variance of the Laplacian as much as lofi does. Same frames as motion707.py (full size, every 8th frame).
import itertools, json
from pathlib import Path
import cv2, numpy as np

from motion707 import ROOTS, OUT

SIGMAS = (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)


def ratios(path):
    cap = cv2.VideoCapture(str(path))
    base, blur, i = [], {s: [] for s in SIGMAS}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % 8 == 0:
            y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
            base.append(cv2.Laplacian(y, cv2.CV_64F).var())
            for s in SIGMAS:
                blur[s].append(cv2.Laplacian(cv2.GaussianBlur(y, (5, 5), s), cv2.CV_64F).var())
        i += 1
    return {s: float(np.mean(blur[s]) / np.mean(base)) for s in SIGMAS}


def main():
    cv2.setNumThreads(4)
    got = json.loads((OUT / "motion.json").read_text())["stats"]
    lines = ["t707 sharpness scale: variance of the Laplacian of the hifi2 clips after a Gaussian blur, as a share of unblurred",
             "mode  " + "  ".join(f"s={s:<4}" for s in SIGMAS) + "  lofi/hifi2  blur that matches lofi"]
    out = {}
    for mode in ("t2v", "fl2v"):
        rs = [ratios(Path(ROOTS[seed]) / "hifi2" / f"{mode}_{case}_s{seed}.mp4")
              for case, seed in itertools.product(("ex1", "ex2"), range(5))]
        mean = [float(np.mean([r[s] for r in rs])) for s in SIGMAS]
        lofi = got[f"{mode}_sharpness"]["lofi"] / got[f"{mode}_sharpness"]["hifi2"]
        match = float(np.interp(lofi, mean[::-1], SIGMAS[::-1]))
        out[mode] = {"sigmas": SIGMAS, "ratio": mean, "lofi_ratio": lofi, "matching_sigma_px": match}
        lines.append(f"{mode:5} " + "  ".join(f"{m:6.3f}" for m in mean) + f"  {lofi:10.3f}  sigma {match:.2f} px")
    (OUT / "blurcal.txt").write_text("\n".join(lines) + "\n")
    (OUT / "blurcal.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
