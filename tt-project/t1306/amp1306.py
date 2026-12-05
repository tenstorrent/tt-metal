#!/usr/bin/env python3
"""Task 1306: observations OUTSIDE RULE-BLOCKS.txt (they never move its verdict). For each forced block k, from the
saves on disk: how far the authors' own fp32 block k, fed the device's input to block k, lands from the CPU's block k
(F_k against C_k), beside the difference of that input (D_(k-1) against C_(k-1)), of the device's block output
(D_k against C_k) and the forced figure (D_k against F_k). CPU only; reads .npy with allow_pickle off."""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cpu", required=True)
ap.add_argument("--dev", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--top", type=int, default=54)
ap.add_argument("--n-pic", type=int, default=2016)
ap.add_argument("--chunk", type=int, default=4032)
a = ap.parse_args()
CPU, DEV = Path(a.cpu), Path(a.dev)


def mm(path):
    return np.load(path, mmap_mode="r", allow_pickle=False) if Path(path).exists() else None


def real(x):  # the device's bf16 bit patterns (int16) as fp32, exactly; anything else as fp32
    if x.dtype == np.int16:
        return (np.ascontiguousarray(x).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return np.asarray(x, dtype=np.float32)


def idx(path):
    return np.load(path, allow_pickle=False).reshape(-1).astype(np.int64)


ci = {n: idx(CPU / f"in_{n}_indices.npy") for n in ("text", "video", "audio")}
di = {n: idx(DEV / f"layout-{n}_indices.npy") for n in ("text", "video", "audio")}
C = {"video": ci["video"][a.n_pic:], "picture": ci["video"][:a.n_pic], "audio": ci["audio"], "text": ci["text"]}
D = {"video": di["video"][a.n_pic:], "picture": di["video"][:a.n_pic], "audio": di["audio"], "text": di["text"]}


def rows(x, sel, dev=False):
    r = x.reshape(-1, x.shape[-1])[sel]
    return real(r) if dev else np.asarray(r, dtype=np.float32)


def sq(x):
    return (x * x).sum(0, dtype=np.float64)


def read(k, cls):
    """Per channel fp64 sums over the class's rows."""
    f, c, d = mm(CPU / f"F{k:02d}.npy"), mm(CPU / f"B{k:02d}.npy"), mm(DEV / f"B{k:02d}.npy")
    pn = f"B{k - 1:02d}.npy" if k else "E.npy"
    cp, dp = mm(CPU / pn), mm(DEV / pn)
    if any(x is None for x in (f, c, d, cp, dp)):
        return None
    S = None
    n = len(C[cls])
    for s0 in range(0, n, a.chunk):
        g = slice(s0, min(n, s0 + a.chunk))
        F, Cc, Dd = rows(f, C[cls][g]), rows(c, C[cls][g]), rows(d, D[cls][g], True)
        Cp, Dp = rows(cp, C[cls][g]), rows(dp, D[cls][g], True)
        s = {"cp2": sq(Cp), "in2": sq(Dp - Cp), "c2": sq(Cc), "own2": sq(F - Cc), "dev2": sq(Dd - Cc), "f2": sq(F),
             "frc2": sq(Dd - F), "sf": F.sum(0, dtype=np.float64), "sc": Cc.sum(0, dtype=np.float64),
             "fc": (F * Cc).sum(0, dtype=np.float64)}
        S = s if S is None else {key: S[key] + s[key] for key in s}
    bulk = np.ones(S["c2"].shape[0], dtype=bool)
    bulk[np.argsort(S["c2"])[-a.top:]] = False
    N = n * S["c2"].shape[0]

    def rel(num, den, m=None):
        m = slice(None) if m is None else m
        return float(np.sqrt(S[num][m].sum() / S[den][m].sum()))

    sf, sc = S["sf"].sum(), S["sc"].sum()
    cov = S["fc"].sum() - sf * sc / N
    pcc = float(cov / np.sqrt((S["f2"].sum() - sf * sf / N) * (S["c2"].sum() - sc * sc / N)))
    return {"in": rel("in2", "cp2"), "own": rel("own2", "c2"), "dev": rel("dev2", "c2"), "f": rel("frc2", "f2"),
            "in_bulk": rel("in2", "cp2", bulk), "own_bulk": rel("own2", "c2", bulk), "dev_bulk": rel("dev2", "c2", bulk),
            "f_bulk": rel("frc2", "f2", bulk), "own_pcc": pcc}


T = ["Task 1306: observations OUTSIDE RULE-BLOCKS.txt (they never move its verdict). Forward 1, LightX2V reference clip, 158 frames,",
     "one seed, one case. C = the authors' code on CPU (fp32), D = the device (blx04 job 675, bf16), F_k = the authors' fp32 block k",
     "on the device's own input to block k. All figures are rel L2 over the class's rows; no reading here says the model is right or fixed.",
     "in   = ||D_(k-1) - C_(k-1)|| / ||C_(k-1)||   the difference entering block k (E for block 0)",
     "own  = ||F_k - C_k|| / ||C_k||               what the authors' own fp32 block makes of that input difference",
     "dev  = ||D_k - C_k|| / ||C_k||               what the device's block makes of it (the rule's block row)",
     "f    = ||D_k - F_k|| / ||F_k||               the device's block against the authors' block on the same input (the rule's f)",
     f"bulk = the same over the channels outside the {a.top} of 5376 with the most CPU energy; PCC = F_k against C_k, all channels",
     "",
     "block class    |    in    own    dev      f |  in-bulk own-bulk dev-bulk  f-bulk | PCC F:C"]
res = {}
for fp in sorted(CPU.glob("F[0-9][0-9].npy")):
    k = int(fp.stem[1:])
    for cls in ("video", "picture", "audio", "text"):
        r = read(k, cls)
        if r is None:
            T.append(f"{k:>5} {cls:<8} | a save is not on disk")
            continue
        res.setdefault(f"{k:02d}", {})[cls] = r
        T.append(f"{k:>5} {cls:<8} | {r['in']:6.3f} {r['own']:6.3f} {r['dev']:6.3f} {r['f']:6.3f} | {r['in_bulk']:8.3f} "
                 f"{r['own_bulk']:8.3f} {r['dev_bulk']:8.3f} {r['f_bulk']:7.3f} | {r['own_pcc']:7.4f}")
        Path(a.out).write_text("\n".join(T + ["", "(still running)"]) + "\n")
Path(a.out).write_text("\n".join(T) + "\n")
Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
print(f"AMP1306 written: {a.out}; blocks {sorted(res)}")
