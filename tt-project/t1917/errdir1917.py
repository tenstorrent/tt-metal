"""task 1917 (update 7577.6 item 4): do the two half-precision results err alike? PCC between (half - fp32) and
(device - fp32) on the saved forward-K model outputs, whole and by latent-frame span. No new run; CPU, seconds.
errdir1917.py <fp32 dir> <half dir> <device pass .pt> [K=0] [rows per latent frame=1008]"""
import sys
from pathlib import Path

import torch

R, H, dev = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
k = int(sys.argv[4]) if len(sys.argv) > 4 else 0
per = int(sys.argv[5]) if len(sys.argv) > 5 else 1008


def pcc(a, b):
    a, b = a.flatten() - a.mean(), b.flatten() - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def cos(a, b):
    return float((a.flatten() * b.flatten()).sum() / (a.norm() * b.norm() + 1e-30))


r = torch.load(R / f"forward{k:02d}.pt", map_location="cpu", weights_only=True)
h = torch.load(H / f"forward{k:02d}.pt", map_location="cpu", weights_only=True)
rec = torch.load(dev, map_location="cpu", weights_only=False)
dv, dva = rec["v"][k].double(), rec["va"][k].double()
nc = r["v"].shape[1] - dv.shape[0]
rv, hv, rva, hva = r["v"][0][nc:].double(), h["v"][0][nc:].double(), r["va"][0].double(), h["va"][0].double()
dv = dv if pcc(dv, rv) >= 0 else -dv
dva = dva if pcc(dva, rva) >= 0 else -dva
n = rv.shape[0] // per
print(f"errdir1917 forward {k + 1}: fp32 {R} half {H} device {dev}; condition rows {nc}, latent frames {n}")
print(f"check: half against fp32 {pcc(hv, rv):.4f}, device against fp32 {pcc(dv, rv):.4f}, device against half {pcc(dv, hv):.4f}")
eh, ed = hv - rv, dv - rv
q = lambda f: round(n * f / 72)  # noqa: E731
for name, s, e in (("whole", 0, n), ("frame 0", 0, 1), ("frames 1-11", 1, q(12)), ("frames 12-42", q(12), q(43)), ("frames 43-70", q(43), n - 1), ("last frame", n - 1, n)):
    a, b = eh[s * per : e * per], ed[s * per : e * per]
    print(f"video {name}: PCC of the two errors {pcc(a, b):.4f} (cosine {cos(a, b):.4f}); error norm over the fp32 norm: half {float(a.norm() / rv[s * per : e * per].norm()):.3f} device {float(b.norm() / rv[s * per : e * per].norm()):.3f}; (device - half) over fp32 {float((b - a).norm() / rv[s * per : e * per].norm()):.3f}")
a, b = hva - rva, dva - rva
print(f"sound whole: PCC of the two errors {pcc(a, b):.4f} (cosine {cos(a, b):.4f}); error norm over the fp32 norm: half {float(a.norm() / rva.norm()):.3f} device {float(b.norm() / rva.norm()):.3f}")
