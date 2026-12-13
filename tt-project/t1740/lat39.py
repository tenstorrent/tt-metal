#!/usr/bin/env python3
"""lat39.py: final latents of the 39-frame LightX2V start-picture reference (authors' code, t1185/cpu-lx) beside the
final latents of its device twin of the same noise (blx04 job 350 of task 1194, commit b6a77fd244e6; the twin's video
is gone, its token rows are kept). Prints per latent frame: PCC, the fit device = a*ref + b, and the mean difference.
Reads only; run with python -I."""
import numpy as np, torch
R = "/home/smarton/fasth3/data/t1185/cpu-lx/"
P = "/home/smarton/fasth3/data/t1194/out/lx/lx-ex4s-n39-f4-a-s44"
dev = np.load(P + ".rows.npy", allow_pickle=False).astype(np.float64)
enc = np.load(P + ".enc.npy", allow_pickle=False).astype(np.float64)
f = [torch.load(R + "forward%02d.pt" % i, map_location="cpu", weights_only=True) for i in range(4)]
x0 = f[0]["x"][0].double().numpy(); x3 = f[3]["x"][0].double().numpy(); v3 = f[3]["v"][0].double().numpy()
print("timestep of forward 3:", f[3]["timestep"].tolist(), " of forward 0:", f[0]["timestep"].tolist())
def stat(a, b):
    a = a.ravel(); b = b.ravel()
    A = np.polyfit(b, a, 1)
    return "pcc %.5f  fit %.4f*ref %+.4f  mean diff %+.4f  rms diff/rms ref %.4f" % (np.corrcoef(a, b)[0, 1], A[0], A[1], (a - b).mean(), np.sqrt(((a - b) ** 2).mean()) / np.sqrt((b ** 2).mean()))
n = 1008
for name, sl in (("first 1008 tokens", slice(0, n)), ("last 1008 tokens", slice(-n, None))):
    print("device start-picture tokens vs reference forward-0 input, %s: %s" % (name, stat(enc, x0[sl])))
    print("device final rows, %s vs device start-picture tokens: %s" % (name, stat(dev[sl], enc)))
d = dev[n:] - x3[n:]
sfit = float((d * v3[n:]).sum() / (v3[n:] ** 2).sum())
print("least-squares s in device final = x3 + s*v3 over the video tokens: %.4f (the last step of the grid is 0.667)" % sfit)
ref = x3 + (1.0 - float(f[3]["timestep"][0])) * v3
print("device final rows vs reference final (x3 + %.4f*v3), all video tokens: %s" % (1.0 - float(f[3]["timestep"][0]), stat(dev[n:], ref[n:])))
for k in range(1, 13):
    sl = slice(k * n, (k + 1) * n)
    print("  latent frame %2d: %s | mean ref %+.4f dev %+.4f | std ref %.4f dev %.4f" % (k, stat(dev[sl], ref[sl]), ref[sl].mean(), dev[sl].mean(), ref[sl].std(), dev[sl].std()))
