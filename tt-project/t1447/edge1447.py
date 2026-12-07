# edge1447.py: unchanged copy of tt-project/t1420/edge1420.py (task 1447 uses it with REF = the hfo clip .yuv of the same seed).
#!/usr/bin/env python3
"""edge1420.py X,Y,W,H REF_FRAMES_DIR NAME=CLIP.yuv ...: blur or content, in one fixed region, task 1420. Per clip, mean over
frames 80-106 of three energies of luma in the region: fine = var(Y - box3), coarser = var(box3 - box9), coarse = var(box9 -
box27), printed as twin / reference, with fine per coarser. A blur lowers fine more than coarser and leaves coarse; fewer or
flatter structures (another pose, quills drawn fewer) lower all three alike. Lossless sources as dcurve1420.py.
The reference may be a twin's .yuv (S against O at 10 s, where no authors' render exists); FRAMES=lo,hi (default 80,106)."""
import os, subprocess, sys
import numpy as np
W, H = 1344, 768
X, Y, BW, BH = [int(v) for v in sys.argv[1].split(",")]
ref_dir, pairs = sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
fs = W * H * 3 // 2
LO, HI = [int(v) for v in os.environ.get("FRAMES", "80,106").split(",")]
def box(a, k):
    c = np.cumsum(np.cumsum(np.pad(a.astype(np.float64), ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
def bands(c):
    out = []
    for t in range(LO, min(HI, len(c) - 1) + 1):
        f = c[t, :W * H].reshape(H, W)[Y - 13:Y + BH + 13, X - 13:X + BW + 13].astype(np.float64)
        b3, b9, b27 = box(f, 3)[12:-12, 12:-12], box(f, 9)[9:-9, 9:-9], box(f, 27)
        out.append(((f[13:-13, 13:-13] - b3).var(), (b3 - b9).var(), (b9 - b27).var()))
    return np.array(out).mean(0)
if ref_dir.endswith(".yuv"):
    r = bands(np.memmap(ref_dir, np.uint8, "r").reshape(-1, fs))
else:
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-framerate", "24", "-i", ref_dir + "/%04d.png", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
    r = bands(np.frombuffer(raw, np.uint8).reshape(-1, fs))
print("region %s, frames %d-%d, twin / reference: fine | coarser | coarse | fine per coarser" % (sys.argv[1], LO, HI))
for name, path in pairs:
    b = bands(np.memmap(path, np.uint8, "r").reshape(-1, fs))
    print("%-4s %.3f | %.3f | %.3f | %.3f" % (name, b[0] / r[0], b[1] / r[1], b[2] / r[2], (b[0] / b[1]) / (r[0] / r[1])))
