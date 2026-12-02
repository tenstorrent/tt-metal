"""What LightX2V's higher Laplacian number is made of, on the lossless frames (task #1160). Added after the rule;
it decides nothing by itself: it says whether the extra energy is steeper edges, overshoot (halos) or grain.

  edge1160.py <tag> <HyperFlow .yuv> <LightX2V .yuv> [<frame>, default 120]

The .yuv files are the device's yuv420p frames at 1344x768. Prints, for the frame:
  - the luma along a line through the sign's large letters (mean of rows 390-397, columns 1150-1341), both clips;
  - per upright letter edge on that line: the step, the steepest one-pixel change and the overshoot past the plateaus;
  - inside the two static windows, LightX2V's power over HyperFlow's by band of spatial frequency.
"""
import sys

import numpy as np

W, H = 1344, 768
WINDOWS = {"sign text": (1150, 300, 192), "leaves": (0, 270, 192)}
BANDS = ((0.01, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.50))


def luma(path, i):
    with open(path, "rb") as f:
        f.seek(i * (W * H * 3 // 2))
        return np.frombuffer(f.read(W * H), np.uint8).reshape(H, W).astype(np.float64)


def edges(p):
    """Upright edges of the line p: (column, step, steepest change, overshoot) where the luma crosses its mid level."""
    lo, hi = np.percentile(p, 10), np.percentile(p, 90)
    mid, out = (lo + hi) / 2, []
    for x in range(8, len(p) - 8):
        if (p[x] - mid) * (p[x + 1] - mid) < 0:
            seg = p[x - 7 : x + 9]
            a, b = np.median(p[x - 7 : x - 3]), np.median(p[x + 5 : x + 9])
            if abs(b - a) < 0.5 * (hi - lo):
                continue
            over = max(seg.max() - max(a, b), min(a, b) - seg.min(), 0.0)
            out.append((x, b - a, float(np.abs(np.diff(seg)).max()), float(over)))
    return out


def bands(a):
    a = a - a.mean()
    win = np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1])[None, :]
    p = np.abs(np.fft.fft2(a * win)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    r = np.hypot(fy, fx)
    return [float(p[(r >= lo) & (r < hi)].sum()) for lo, hi in BANDS]


def main():
    tag, i = sys.argv[1], int(sys.argv[4]) if len(sys.argv) > 4 else 120
    y = {"hf": luma(sys.argv[2], i), "lx": luma(sys.argv[3], i)}
    line = {t: y[t][390:398, 1150:1342].mean(axis=0) for t in y}
    for t in ("hf", "lx"):
        print(f"{tag} f{i} {t} line (rows 390-397, columns 1150-1341): " + " ".join(f"{v:.0f}" for v in line[t]))
    for t in ("hf", "lx"):
        e = edges(line[t])
        print(f"{tag} f{i} {t} letter edges on the line: {len(e)}; mean |step| {np.mean([abs(s) for _, s, _, _ in e]):.1f}, "
              f"mean steepest one-pixel change {np.mean([g for _, _, g, _ in e]):.1f}, mean overshoot past the plateau "
              f"{np.mean([o for _, _, _, o in e]):.1f}, largest {max(o for _, _, _, o in e):.1f} (luma levels of 255)")
    for wn, (x0, y0, side) in WINDOWS.items():
        b = {t: bands(y[t][y0 : y0 + side, x0 : x0 + side]) for t in y}
        print(f"{tag} f{i} {wn}: LightX2V power / HyperFlow power by spatial frequency (cycles a pixel) "
              + ", ".join(f"{lo:.2f}-{hi:.2f}: {b['lx'][k] / b['hf'][k]:.2f}" for k, (lo, hi) in enumerate(BANDS))
              + f"; luma range hf {y['hf'][y0:y0+side, x0:x0+side].min():.0f}-{y['hf'][y0:y0+side, x0:x0+side].max():.0f} "
              f"lx {y['lx'][y0:y0+side, x0:x0+side].min():.0f}-{y['lx'][y0:y0+side, x0:x0+side].max():.0f}")


if __name__ == "__main__":
    main()
