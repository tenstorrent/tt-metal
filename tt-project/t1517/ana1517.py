# SPDX-License-Identifier: Apache-2.0
"""Task 1517: where the device's velocity error against the float32 reference sits, per forward (seed 42, arm O).

  ana1517.py <dump folder> <reference folder> [<bf16 folder> <K>]

Rows of a forward's video velocity are 32 latent frames x 24 x 42 tokens x 96 channels. Per forward: the relative
error per latent frame (first, middle, last and the worst), and the share of the error energy that survives a
4x4x4 box average (frames x rows x columns) beside the same share of the reference's own velocity: a share above
the reference's means the error is smoother than the picture content, a share below it means it is noise-like.
"""
import sys
from pathlib import Path

import numpy as np
import torch

COND, NV, T, H, W = 1008, 32256, 32, 24, 42


def ref_v(folder, i):
    f = torch.load(Path(folder) / f"forward{i:02d}.pt", map_location="cpu")
    v = f["v"].float().reshape(-1, f["v"].shape[-1])
    return v[COND if v.shape[0] > NV else 0 :][:NV].numpy()


def low_share(a):
    g = a.reshape(T, H, W, -1).astype(np.float64)
    lo = g[:, :, :40].reshape(T // 4, 4, H // 4, 4, 10, 4, -1).mean(axis=(1, 3, 5))
    return float((lo**2).sum() * 64 / ((g[:, :, :40] ** 2).sum() + 1e-30))


def row(tag, a, b):
    d = (a - b).astype(np.float64)
    per = np.sqrt((d.reshape(T, -1) ** 2).sum(1) / ((b.astype(np.float64).reshape(T, -1) ** 2).sum(1) + 1e-30))
    scale = float((a.astype(np.float64) * b).sum() / ((b.astype(np.float64) ** 2).sum() + 1e-30))
    print(
        f"{tag}: rel {np.linalg.norm(d) / np.linalg.norm(b):.4f}  per frame first {per[0]:.3f} mid {per[T // 2]:.3f} "
        f"last {per[-1]:.3f} worst {per.max():.3f} (frame {int(per.argmax())})  best fit scale {scale:.4f}  "
        f"low-pass share: error {low_share(d):.3f}, reference {low_share(b):.3f}"
    )
    return d


if __name__ == "__main__":
    dump, ref = Path(sys.argv[1]), sys.argv[2]
    for i in range(6):
        row(f"forward {i} device v against float32", np.load(dump / f"f{i:02d}-v.npy")[:NV].astype(np.float32), ref_v(ref, i))
    if len(sys.argv) > 4:
        k = int(sys.argv[4])
        r = ref_v(ref, k)
        dd = row(f"forward {k} device v against float32", np.load(dump / f"f{k:02d}-v.npy")[:NV].astype(np.float32), r)
        db = row(f"forward {k} bf16 CPU v against float32", ref_v(sys.argv[3], k), r)
        print(f"forward {k}: cosine of the two errors {float((dd * db).sum() / (np.linalg.norm(dd) * np.linalg.norm(db))):.4f}")
