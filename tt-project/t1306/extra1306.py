#!/usr/bin/env python3
"""Task 1306, run 4824: observations OUTSIDE RULE-BLOCKS.txt, from the two saves already on disk. They never move the
rule's verdict; they say where in the rows' channels and frames the rule's rel L2 sits.

Why: the rule's rel L2 and PCC are taken over all 5376 channels at once, and a few channels hold almost all of the
stream's energy from block 1 on. This read gives, per saved point and class, the same difference per channel:

  rel       ||device - cpu|| / ||cpu|| over all channels (the rule's own figure, as a check of this reader)
  top       share of the CPU's energy in the TOP channels (the --top channels with the most CPU energy at that point)
  bulk      rel L2 over the other channels only
  cen       rel L2 after each channel's mean over the rows is taken off on each side (the part that varies by row)
  q50, q90  median and 90th percentile over channels of the per-channel rel L2
  >0.30     share of channels whose per-channel rel L2 is over 0.30
  p50, p10  median and 10th percentile over channels of the per-channel PCC
  frames    (video rows) per latent frame, rel L2 over the bulk channels: lowest, median, highest and its frame

Forced rows (the authors' fp32 block k on the device's own input, F{k}.npy): the same columns for D_k against F_k,
and the per-channel median of ||D_k - F_k|| / ||F_k - D_(k-1)|| (the difference against the block's own update).

Reads .npy with allow_pickle off; run with python -I. Usage:
  extra1306.py --cpu DIR --dev DIR --out FILE [--points E,0,1,...] [--top 54] [--n-pic 2016]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cpu", required=True)
ap.add_argument("--dev", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--points", default="E,0,1,5,10,15,17,18,20,22,24,26,28,30,31,32,34,36,37,38,40,42,44,46,48,49")
ap.add_argument("--top", type=int, default=54)
ap.add_argument("--n-pic", type=int, default=2016)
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
C = {"video": ci["video"][a.n_pic:], "picture": ci["video"][:a.n_pic], "audio": ci["audio"]}
D = {"video": di["video"][a.n_pic:], "picture": di["video"][:a.n_pic], "audio": di["audio"]}
pos = np.load(CPU / "in_position_ids.npy", allow_pickle=False).reshape(-1, 3)
frame_of = pos[C["video"]][:, 0]
frames = np.unique(frame_of)
groups = {"video": [np.nonzero(frame_of == f)[0] for f in frames], "picture": [np.arange(len(C["picture"]))],
          "audio": [np.arange(len(C["audio"]))]}
notes = [f"video rows: {len(frames)} values of the first position column, rows per value "
         f"{sorted({len(g) for g in groups['video']})} (taken as the latent frames)"]


def rows(x, sel, dev=False):
    r = x.reshape(-1, x.shape[-1])[sel]
    return real(r) if dev else np.asarray(r, dtype=np.float32)


def sums(base, other, cls, base_dev=False, other_dev=True, minus=None):
    """Per group and channel, fp64 sums of base, other, their squares, product and squared difference.
    base and other: (array, index per class); minus: an array taken off the base for the update column."""
    out = None
    for gi, g in enumerate(groups[cls]):
        b = rows(base[0], base[1][cls][g], base_dev)
        o = rows(other[0], other[1][cls][g], other_dev)
        e = o - b
        s = [b.sum(0, dtype=np.float64), o.sum(0, dtype=np.float64), (b * b).sum(0, dtype=np.float64),
             (o * o).sum(0, dtype=np.float64), (b * o).sum(0, dtype=np.float64), (e * e).sum(0, dtype=np.float64)]
        if minus is not None:
            u = b - rows(minus[0], minus[1][cls][g], True)
            s.append((u * u).sum(0, dtype=np.float64))
        if out is None:
            out = np.zeros((len(groups[cls]), len(s), b.shape[-1]))
        out[gi] = np.stack(s)
    return out, sum(len(g) for g in groups[cls])


def stats(S, n, cls):
    sb, so, sbb, soo, sbo, see = (S[:, i].sum(0) for i in range(6))
    order = np.argsort(sbb)
    top, rest = order[-a.top:], order[:-a.top]
    q = np.sqrt(see / np.maximum(sbb, 1e-30))
    bvar, ovar = sbb - sb * sb / n, soo - so * so / n
    evar = see - (so - sb) ** 2 / n
    cov = sbo - sb * so / n
    pc = cov / np.sqrt(np.maximum(bvar * ovar, 1e-60))
    r = dict(rel=float(np.sqrt(see.sum() / sbb.sum())), top=float(sbb[top].sum() / sbb.sum()),
             bulk=float(np.sqrt(see[rest].sum() / sbb[rest].sum())), cen=float(np.sqrt(evar.sum() / bvar.sum())),
             q50=float(np.median(q)), q90=float(np.percentile(q, 90)), over=float((q > 0.30).mean()),
             p50=float(np.median(pc)), p10=float(np.percentile(pc, 10)))
    if S.shape[1] > 6:
        suu = S[:, 6].sum(0)
        r["u"] = float(np.sqrt(see.sum() / suu.sum()))
        r["u50"] = float(np.median(np.sqrt(see / np.maximum(suu, 1e-30))))
        r["ubulk"] = float(np.sqrt(see[rest].sum() / suu[rest].sum()))
    if cls == "video" and S.shape[0] > 1:
        f = np.sqrt(S[:, 5][:, rest].sum(1) / S[:, 2][:, rest].sum(1))
        r["frames"] = dict(lo=float(f.min()), med=float(np.median(f)), hi=float(f.max()), at=int(np.argmax(f)),
                           head=[round(float(v), 3) for v in f[:3]], tail=[round(float(v), 3) for v in f[-3:]])
    return r


def name(p):
    return "E" if p == "E" else f"B{int(p):02d}"


def line(tag, r):
    s = (f"{tag:<12}| {r['rel']:6.3f} {r['top']:6.3f} {r['bulk']:6.3f} {r['cen']:6.3f} | {r['q50']:6.3f} {r['q90']:6.3f} "
         f"{r['over']:5.2f} | {r['p50']:7.4f} {r['p10']:7.4f}")
    if "u" in r:
        s += f" | u {r['u']:6.3f} u-bulk {r['ubulk']:6.3f} u-q50 {r['u50']:6.3f}"
    if "frames" in r:
        f = r["frames"]
        s += f" | frames {f['lo']:.3f} {f['med']:.3f} {f['hi']:.3f} @{f['at']} first {f['head']} last {f['tail']}"
    return s


T = ["Task 1306: observations OUTSIDE RULE-BLOCKS.txt (they never move its verdict). Forward 1, LightX2V reference clip, 158 frames,",
     "device (blx04 job 675, bf16) against the authors' code on CPU (fp32), the CPU the base. Per channel where the rule reads all at once.",
     f"TOP = the {a.top} channels of 5376 with the most CPU energy at that point; bulk = the others; cen = each channel's row mean taken off.",
     "columns: point | rel  top  bulk  cen | q50  q90  >0.30 | p50  p10 | (video) frames: lowest median highest @frame, first 3, last 3 (bulk channels)",
     ""]
res = {"points": {}, "forced": {}}
for cls in ("video", "picture", "audio"):
    T.append(f"{cls} rows")
    for p in a.points.split(","):
        n_ = name(p)
        c, d = mm(CPU / f"{n_}.npy"), mm(DEV / f"{n_}.npy")
        if c is None or d is None:
            T.append(f"{n_:<12}| not on disk on one side")
            continue
        S, n = sums((c, C), (d, D), cls)
        r = stats(S, n, cls)
        res["points"].setdefault(cls, {})[n_] = r
        T.append(line(n_, r))
        Path(a.out).write_text("\n".join(T + ["", "(still running)"]) + "\n")
    T.append("")
T += ["forced rows: D_k against F_k (the authors' fp32 block k on the device's own input to block k), F_k the base;",
      "u = ||D_k - F_k|| / ||F_k - D_(k-1)|| over all channels, u-bulk over the bulk channels, u-q50 the per-channel median", ""]
for cls in ("video", "picture", "audio"):
    T.append(f"{cls} rows")
    for fp in sorted(CPU.glob("F[0-9][0-9].npy")):
        k = int(fp.stem[1:])
        f, d = mm(fp), mm(DEV / f"B{k:02d}.npy")
        prev = mm(DEV / (f"B{k - 1:02d}.npy" if k else "E.npy"))
        if d is None or prev is None:
            T.append(f"F{k:02d}        | the device's block {k} or its input is not on disk")
            continue
        S, n = sums((f, C), (d, D), cls, minus=(prev, D))
        r = stats(S, n, cls)
        res["forced"].setdefault(cls, {})[f"F{k:02d}"] = r
        T.append(line(f"D{k:02d} vs F{k:02d}", r))
        Path(a.out).write_text("\n".join(T + ["", "(still running)"]) + "\n")
    T.append("")
T += notes
Path(a.out).write_text("\n".join(T) + "\n")
Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
print(f"EXTRA1306 written: {a.out}; points {len(res['points'].get('video', {}))}, forced {len(res['forced'].get('video', {}))}")
