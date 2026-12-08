# SPDX-License-Identifier: Apache-2.0
"""Task 1517: are the forward-0 velocity errors of the three device jobs the same error (a fixed device-side
difference) or three different ones (rounding)? Pairwise cosine of the errors against the float32 reference, the
error of one device job against another, and where the common part sits (per latent frame, per channel).

  err1517.py <reference folder> <bf16 folder> name=<dump folder> ...
"""
import sys
from pathlib import Path

import numpy as np
import torch

COND, NV, T, H, W = 1008, 32256, 32, 24, 42


def ref_v(folder, i=0):
    f = torch.load(Path(folder) / f"forward{i:02d}.pt", map_location="cpu")
    v = f["v"].float().reshape(-1, f["v"].shape[-1])
    return v[COND if v.shape[0] > NV else 0 :][:NV].numpy().astype(np.float64)


def cos(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


if __name__ == "__main__":
    r = ref_v(sys.argv[1])
    v = {"bf16cpu": ref_v(sys.argv[2])}
    for a in sys.argv[3:]:
        n, p = a.split("=", 1)
        v[n] = np.load(Path(p) / "f00-v.npy")[:NV].astype(np.float64)
    e = {n: x - r for n, x in v.items()}
    names = list(e)
    nr = np.linalg.norm(r)
    for n in names:
        print(f"{n}: forward-0 velocity error against float32, rel {np.linalg.norm(e[n]) / nr:.4f}")
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            print(
                f"{a} / {b}: cosine of the two errors {cos(e[a], e[b]):.4f}; one against the other rel "
                f"{np.linalg.norm(v[a] - v[b]) / nr:.4f}"
            )
    dev = [n for n in names if n != "bf16cpu"]
    if len(dev) > 1:
        m = sum(e[n] for n in dev) / len(dev)
        print(f"mean of the {len(dev)} device errors: rel {np.linalg.norm(m) / nr:.4f} (rounding alone would give about "
              f"{np.sqrt(sum(np.linalg.norm(e[n]) ** 2 for n in dev)) / len(dev) / nr:.4f}); cosine with the bf16 CPU error {cos(m, e['bf16cpu']):.4f}")
        g = m.reshape(T, H, W, -1)
        rg = r.reshape(T, H, W, -1)
        per_t = np.sqrt((g**2).sum((1, 2, 3)) / (rg**2).sum((1, 2, 3)))
        per_c = np.sqrt((g**2).sum((0, 1, 2)) / (rg**2).sum((0, 1, 2)))
        per_h = np.sqrt((g**2).sum((0, 2, 3)) / (rg**2).sum((0, 2, 3)))
        per_w = np.sqrt((g**2).sum((0, 1, 3)) / (rg**2).sum((0, 1, 3)))
        f = lambda x: " ".join(f"{y:.3f}" for y in x)
        print("common part, rel per latent frame:", f(per_t))
        print("common part, rel per token row (24):", f(per_h))
        print("common part, rel per token column (42):", f(per_w))
        o = np.argsort(per_c)
        print("common part, rel per channel: median %.3f, 5 lowest %s, 5 highest %s" % (np.median(per_c), [(int(c), round(float(per_c[c]), 3)) for c in o[:5]], [(int(c), round(float(per_c[c]), 3)) for c in o[-5:]]))
        res = {n: e[n] - m for n in dev}
        for n in dev:
            print(f"{n}: its own part after the common part is taken out, rel {np.linalg.norm(res[n]) / nr:.4f}")
        # mean offset per channel of the common error (a bias) beside the reference's own
        print("common part, mean over tokens per channel: rms %.5f against the reference's %.5f; mean abs of all rows %.5f" % (
            float(np.sqrt((m.mean(0) ** 2).mean())), float(np.sqrt((r.mean(0) ** 2).mean())), float(np.abs(m).mean())))
