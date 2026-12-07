#!/usr/bin/env python3
"""dcurve1420.py REF_FRAMES_DIR NAME=CLIP.yuv ...: the head-fur detail of every frame, from the lossless sources (no x264),
task 1420. A note beside RULE-1420.txt's P1 (which reads frames 8, 24 and 96 on the encoded clips): it says whether a
reading at one frame holds over the frames around it. Window and measure as perframe1420.py (BOX=100,330,320,240: variance
of the Laplacian of luma), as a ratio twin / reference per frame, so the start picture's share cancels. Luma only; the
reference's PNG frames go through ffmpeg (swscale) to yuv420p as in its encode, a twin's .yuv is the tree's own export."""
import subprocess, sys
import numpy as np
W, H = 1344, 768
X0, Y0, BW, BH = 100, 330, 320, 240
ref_dir, pairs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
fs = W * H * 3 // 2
def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())
def box(a, k):  # centred k x k mean, valid area only: shape (h - k + 1, w - k + 1)
    c = np.cumsum(np.cumsum(np.pad(a.astype(np.float64), ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
def hfmf(f):  # fine detail per unit of coarser detail: var(Y - box3) / var(box3 - box9) on the common valid area
    b3, b9 = box(f, 3)[3:-3, 3:-3], box(f, 9)
    return float((f[4:-4, 4:-4] - b3).var() / (b3 - b9).var())
def curve(y):
    win = [f[Y0:Y0 + BH, X0:X0 + BW].astype(np.float32) for f in y]
    return (np.array([lap(w) for w in win]), np.array([lap(f.astype(np.float32)) for f in y]),
            np.array([hfmf(w) for w in win]))
raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-framerate", "24", "-i", ref_dir + "/%04d.png", "-f", "rawvideo",
                      "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
ref, refw, refn = curve(np.frombuffer(raw, np.uint8).reshape(-1, fs)[:, :W * H].reshape(-1, H, W))
n = len(ref)
print("frames %d; ratio = twin / reference of the window's Laplacian variance, per frame, before the encode" % n)
print("arm  | f8    f24   f48   f72   f96   f%d | mean 24..%d | mean 80..%d | lowest (frame) | highest (frame) | frames under 0.95 of 24..%d"
      % (n - 1, n - 1, n - 1, n - 1))
for name, path in pairs:
    c, cw, cn = curve(np.fromfile(path, np.uint8).reshape(-1, fs)[:, :W * H].reshape(-1, H, W))
    r, rw, rn = c[:n] / ref, cw[:n] / refw, cn[:n] / refn
    late, tail = r[24:], r[80:]
    print("%-4s | %s | %.3f | %.3f | %.3f (%d) | %.3f (%d) | %d of %d" % (
        name, " ".join("%.3f" % r[f] for f in (8, 24, 48, 72, 96, n - 1)), late.mean(), tail.mean(),
        late.min(), int(late.argmin()) + 24, late.max(), int(late.argmax()) + 24, int((late < 0.95).sum()), len(late)))
    print("     whole frame, same measure: mean 24..%d %.3f, mean 80..%d %.3f, f96 %.3f | window, fine detail per unit of coarser "
          "detail (var(Y-box3)/var(box3-box9)): mean 24..%d %.3f, mean 80..%d %.3f, f96 %.3f"
          % (n - 1, rw[24:].mean(), n - 1, rw[80:].mean(), rw[96], n - 1, rn[24:].mean(), n - 1, rn[80:].mean(), rn[96]))
