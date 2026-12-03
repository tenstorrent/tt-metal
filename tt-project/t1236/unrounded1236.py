# unrounded1236.py: the rule's number (first.py's static text, pair1236.py's formula) without rounding, and the
# PSNR / PCC first pass of the two-pass clip against each one-pass clip (grey, full-range decode, whole frame).
import subprocess, sys
import numpy as np
X = "/home/smarton/fasth3/private/two-pass-erosmax/clips"
W, H = 1344, 768
WIN = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}
def dec(n):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{X}/{n}.mp4", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)
def static(y, w):
    x0, y0, s = w
    win = y[:, y0:y0 + s, x0:x0 + s].astype(np.float32)
    d = win[1:] - win[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return float(np.abs(d).mean((1, 2))[24:].mean())
for label, ones in (("v1t", ("f6", "f8", "f4")), ("v1tm025", ("f8",))):
    b = dec(f"{label}-ex4s-10-f8-2p-s44")
    sb = {k: static(b, w) for k, w in WIN.items()}
    for f in ones:
        a = dec(f"{label}-ex4s-10-{f}-eu-s44")
        n = min(len(a), len(b))
        row = []
        for k, w in WIN.items():
            sa = static(a, w)
            row.append(f"{k} one pass {sa:.5f} two-pass {sb[k]:.5f} R {sb[k] / sa:.4f}")
        ps, pc = [], []
        for t in range(0, n, 8):
            fa, fb = a[t].astype(np.float32), b[t].astype(np.float32)
            ps.append(10 * np.log10(255 ** 2 / max(float(((fa - fb) ** 2).mean()), 1e-9)))
            pc.append(float(np.corrcoef(fa.ravel(), fb.ravel())[0, 1]))
        print(f"UNR1236 {label} two-pass against one pass {f}: " + " | ".join(row) + f" | PSNR mean {np.mean(ps):.2f} f0 {ps[0]:.2f} min {min(ps):.2f} | PCC mean {np.mean(pc):.4f} f0 {pc[0]:.4f} min {min(pc):.4f} ({len(ps)} frames, every 8th)")
