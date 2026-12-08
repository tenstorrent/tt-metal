# SPDX-License-Identifier: Apache-2.0
"""Task 1517: per-forward rows of the device dump (arm O, seed 42) against the float32 CPU reference, and of the
bf16 CPU forward against both. Prints one row per forward and kind; writes the same rows as JSON lines.

  cmp1517.py dev <dump folder with fNN-{x,v,xa,va}.npy> <reference folder with forwardNN.pt> <out.jsonl>
  cmp1517.py bf16 <bf16 folder> <reference folder> <K> <out.jsonl> [<dump folder>]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

COND = 1008  # the reference's start-picture rows; the device tensors hold the 32256 video rows after them
NV, NA = 32256, 356
SIG_V = [1.0, 0.982656, 0.914643, 0.674756, 0.385224, 0.159055, 0.0]
SIG_A = [1.0, 0.934055, 0.728177, 0.341522, 0.135436, 0.045150, 0.0]


def stats(a, b):
    """a against b (b is the reference): cosine, PSNR over b's range, relative error |a-b| / |b|, mean offset."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    d = a - b
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    mse = float(np.mean(d * d))
    rng = float(b.max() - b.min())
    return {
        "cos": round(cos, 6),
        "psnr": round(10 * np.log10(rng * rng / (mse + 1e-30)), 2),
        "rel": round(float(np.linalg.norm(d) / (np.linalg.norm(b) + 1e-30)), 5),
        "offset": round(float(d.mean()), 6),
        "rms": round(float(np.sqrt(np.mean(b * b))), 5),
    }


def ref_forward(folder, i):
    f = torch.load(Path(folder) / f"forward{i:02d}.pt", map_location="cpu")
    g = lambda k, lo, n: f[k].float().reshape(-1, f[k].shape[-1])[lo : lo + n].numpy()
    lo_v = COND if f["v"].reshape(-1, f["v"].shape[-1]).shape[0] > NV else 0
    return {"x": g("x", COND, NV), "v": g("v", lo_v, NV), "xa": g("xa", 0, NA), "va": g("va", 0, NA)}


def dev_forward(folder, i):
    p = Path(folder)
    n = {"x": NV, "v": NV, "xa": NA, "va": NA}
    return {k: np.load(p / f"f{i:02d}-{k}.npy")[: n[k]].astype(np.float32) for k in n}


def emit(out, row):
    print(json.dumps(row))
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")


def cmd_dev(dump, ref, out):
    Path(out).unlink(missing_ok=True)
    prev = None
    for i in range(6):
        d, r = dev_forward(dump, i), ref_forward(ref, i)
        for k in ("x", "v", "xa", "va"):
            emit(out, {"forward": i, "kind": k, "what": "device against float32 reference", **stats(d[k], r[k])})
        # the velocity error as a share of what the step moves: |dv| * (sigma_i - sigma_next) against the state's rms
        for k, s in (("v", SIG_V), ("va", SIG_A)):
            dv = (d[k].astype(np.float64) - r[k]) * (s[i] - s[i + 1])
            emit(out, {"forward": i, "kind": k, "what": "step error added by this forward (rms), state rms beside it",
                       "added_rms": round(float(np.sqrt(np.mean(dv * dv))), 6),
                       "state_rms": round(float(np.sqrt(np.mean(r["x" if k == "v" else "xa"].astype(np.float64) ** 2))), 5)})
        if prev is not None:  # the device's own step in float32 against the rows it really carried on with
            for kx, kv, s in (("x", "v", SIG_V), ("xa", "va", SIG_A)):
                step = (s[i - 1] - s[i]) * prev[kv].astype(np.float64)  # the reference's step: x + (sigma - sigma_next) * v
                st = stats(d[kx], prev[kx].astype(np.float64) + step)
                alt = stats(d[kx], prev[kx].astype(np.float64) - step)
                emit(out, {"forward": i, "kind": kx, "what": "device rows against the float32 step of its own previous rows and velocity (x + c*v; x - c*v beside it)", **st, "cos_minus": alt["cos"], "rel_minus": alt["rel"]})
        prev = d


def cmd_bf16(bf, ref, k, out, dump=None):
    Path(out).unlink(missing_ok=True)
    k = int(k)
    b, r = ref_forward(bf, k), ref_forward(ref, k)
    for kind in ("x", "v", "xa", "va"):
        emit(out, {"forward": k, "kind": kind, "what": "bf16 CPU against float32 reference", **stats(b[kind], r[kind])})
    if dump:
        d = dev_forward(dump, k)
        for kind in ("v", "va"):
            emit(out, {"forward": k, "kind": kind, "what": "device against float32 reference", **stats(d[kind], r[kind])})
            emit(out, {"forward": k, "kind": kind, "what": "device against bf16 CPU", **stats(d[kind], b[kind])})
            e_b = (b[kind].astype(np.float64) - r[kind]).ravel()
            e_d = (d[kind].astype(np.float64) - r[kind]).ravel()
            c = float(e_b @ e_d / (np.linalg.norm(e_b) * np.linalg.norm(e_d) + 1e-30))
            emit(out, {"forward": k, "kind": kind, "what": "the two errors against float32: cosine between (bf16 CPU - ref) and (device - ref), and their sizes",
                       "err_cos": round(c, 4), "bf16_err_rms": round(float(np.sqrt(np.mean(e_b**2))), 6),
                       "dev_err_rms": round(float(np.sqrt(np.mean(e_d**2))), 6)})


if __name__ == "__main__":
    {"dev": cmd_dev, "bf16": cmd_bf16}[sys.argv[1]](*sys.argv[2:])
