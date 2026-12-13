#!/usr/bin/env python3
"""lat.py <reference folder> <twin prefix> <forwards>: latents of a start-picture reference made with the authors'
code (its forwardNN.pt states) beside the kept token rows of its device twin of the same noise (<prefix>.rows.npy,
<prefix>.enc.npy). Prints the start-picture tokens' size against the reference's, and per latent frame of the final
video latents: PCC, std of each, their ratio and the mean difference. Reads only; run with python -I."""
import sys, numpy as np, torch
R, P, F = sys.argv[1].rstrip("/") + "/", sys.argv[2], int(sys.argv[3])
dev = np.load(P + ".rows.npy", allow_pickle=False).astype(np.float64)
enc = np.load(P + ".enc.npy", allow_pickle=False).astype(np.float64)
f0 = torch.load(R + "forward00.pt", map_location="cpu", weights_only=True)
fl = torch.load(R + "forward%02d.pt" % (F - 1), map_location="cpu", weights_only=True)
x0 = f0["x"][0].double().numpy(); xl = fl["x"][0].double().numpy(); vl = fl["v"][0].double().numpy()
n = enc.shape[0]
pcc = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
print("%s | %s | tokens %d, start-picture tokens %d, last timestep %s" % (R, P.split("/")[-1], dev.shape[0], n, [round(float(t), 4) for t in fl["timestep"].tolist()]))
print("start-picture tokens, device against reference: pcc %.5f  std ratio %.4f  mean diff %+.4f | device final rows' start-picture tokens against device's own: std ratio %.4f" % (
    pcc(enc, x0[:n]), enc.std() / x0[:n].std(), (enc - x0[:n]).mean(), dev[:n].std() / enc.std()))
s = float(((dev[n:] - xl[n:]) * vl[n:]).sum() / (vl[n:] ** 2).sum())
ref = xl + (1.0 - float(fl["timestep"][0])) * vl
print("last step: least-squares %.4f against the grid's %.4f | all video tokens pcc %.5f std ratio %.4f mean diff %+.4f" % (
    s, 1.0 - float(fl["timestep"][0]), pcc(dev[n:], ref[n:]), dev[n:].std() / ref[n:].std(), (dev[n:] - ref[n:]).mean()))
K = dev.shape[0] // n
rows = []
for k in range(1, K):
    sl = slice(k * n, (k + 1) * n)
    rows.append("f%d %.4f/%.4f/%+.4f" % (k, pcc(dev[sl], ref[sl]), dev[sl].std() / ref[sl].std(), (dev[sl] - ref[sl]).mean()))
print("per latent frame pcc/std ratio/mean diff: " + "  ".join(rows))
