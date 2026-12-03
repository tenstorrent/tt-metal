#!/usr/bin/env python
"""feat1182.py <comfy dir> <device run .blocks dir> <out txt>: task #1182's second reading of the same rows. CPU only.

A copy of tt-project/t1176/feat1176.py; <comfy dir> is blocks1182.py's output (ComfyUI's forward 1 on the device's
own text rows), so both sides start from equal text rows. Only the titles differ.

cmp1176.py's PCC runs over every element, and ComfyUI's block outputs carry a few very large features (the norm of
the audio rows grows from 1548 at entry to 12.4 million after block 50), so that PCC is mostly those features. Here
every feature column is first put on ComfyUI's own scale (minus its mean over the segment's rows, over its standard
deviation), so each of the 5376 features counts the same:
  std PCC, std rel err   PCC and |device - ComfyUI| / |ComfyUI| over the standardized rows
  col-median, col-p5     the median and the 5th percentile of the per-feature PCC (over the segment's rows)
  top-8 share            the share of ComfyUI's squared norm in its 8 largest feature columns
It also lists the text rows at entry one by one (the gate's miss). One device run (run 2 is bit-equal to run 1).
Reads only (.npy with pickle off, torch.load weights_only); writes <out txt> and <out txt>.json.
Run with -I from a folder that holds no downloaded tree.
"""
import json
import pathlib
import sys

import numpy as np
import torch

BLOCKS = 50
LEVELS = (0.9999, 0.999, 0.99, 0.95)
KINDS = ("audio", "video", "text")


def dev(path):
    return torch.load(path, map_location="cpu", weights_only=True).to(torch.float32).numpy()


def pcc(a, b):
    a0, b0 = a.ravel() - a.mean(), b.ravel() - b.mean()
    den = np.sqrt(float(a0 @ a0) * float(b0 @ b0))
    return float(a0 @ b0) / den if den else None


def feat(dk, ck):
    dk, ck = dk.astype(np.float64), ck.astype(np.float64)
    mu, sd = ck.mean(axis=0), ck.std(axis=0)
    ok = sd > 0
    zc, zd = (ck[:, ok] - mu[ok]) / sd[ok], (dk[:, ok] - mu[ok]) / sd[ok]
    d0 = dk[:, ok] - dk[:, ok].mean(axis=0)
    den = np.sqrt((d0 * d0).sum(axis=0)) * np.sqrt((zc * zc).sum(axis=0))
    col = ((d0 * zc).sum(axis=0) / np.where(den > 0, den, np.nan))[den > 0]
    e = (ck * ck).sum(axis=0)
    return {"std_pcc": pcc(zd, zc), "std_rel": float(np.linalg.norm(zd - zc) / np.linalg.norm(zc)),
            "col_med": float(np.median(col)), "col_p5": float(np.percentile(col, 5)),
            "top8": float(np.sort(e)[-8:].sum() / e.sum()), "cols": int(ok.sum())}


def main():
    comfy, run, txt = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    layout = json.loads((comfy / "layout.json").read_text())
    spans = {k: (int(a), int(b)) for a, b, k in layout["segments"]}
    n = int(layout["seq_len"])
    lines, rows = [], []

    def say(s=""):
        lines.append(s)
        print(s, flush=True)

    say("Task 1182, second reading: every feature column on the scale of ComfyUI's rows (feat1182.py);")
    say("ComfyUI here ran on the device's own 270 text rows, so both sides enter block 1 with equal text rows")
    say(f"ComfyUI rows: {comfy}; device run 1: {run} (blx04 job 289, task #1176)")
    for i in range(-1, BLOCKS):
        c = np.load(comfy / ("in.npy" if i < 0 else f"b{i:02d}.npy"), allow_pickle=False)
        d = dev(run / ("in.all.pt" if i < 0 else f"b{i:02d}.pt"))[:n]
        rec = {"block": i + 1}
        for k in KINDS:
            a, b = spans[k]
            rec[k] = feat(d[a:b], c[a:b])
        rows.append(rec)
        if i < 0:
            a, b = spans["text"]
            dk, ck = d[a:b].astype(np.float64), c[a:b].astype(np.float64)
            d0, c0 = dk - dk.mean(axis=1, keepdims=True), ck - ck.mean(axis=1, keepdims=True)
            rp = (d0 * c0).sum(axis=1) / np.sqrt((d0 * d0).sum(axis=1) * (c0 * c0).sum(axis=1))
            rr = np.linalg.norm(dk - ck, axis=1) / np.linalg.norm(ck, axis=1)
            rn = np.linalg.norm(ck, axis=1)
            scale = float((dk * ck).sum() / (ck * ck).sum())
            say()
            say(f"TEXT rows at entry ({b - a} rows), row by row: PCC median {np.median(rp):.6f}, lowest {rp.min():.6f}; "
                f"rows under 0.9999: {int((rp < 0.9999).sum())}, under 0.999: {int((rp < 0.999).sum())}, "
                f"under 0.99: {int((rp < 0.99).sum())}; rel err median {np.median(rr):.4f}, largest {rr.max():.4f}; "
                f"least-squares scale of the device on ComfyUI {scale:.4f}")
            worst = np.argsort(rp)[:10]
            say("  10 lowest rows (row, PCC, rel err, ComfyUI norm): "
                + "; ".join(f"{int(j)} {rp[j]:.5f} {rr[j]:.4f} {rn[j]:.1f}" for j in worst))
            q = [(int(s), int(min(s + 30, b - a))) for s in range(0, b - a, 30)]
            say("  median row PCC by 30 rows: " + " ".join(f"{s}-{e}:{np.median(rp[s:e]):.5f}" for s, e in q))
            say(f"  ComfyUI row norm: median {np.median(rn):.1f}, largest {rn.max():.1f} (row {int(rn.argmax())})")
            rec["text_rows"] = {"pcc": rp.tolist(), "rel": rr.tolist(), "norm": rn.tolist(), "scale": scale}
            say()
            say("block | " + " | ".join(f"{k}: std PCC  std rel err  col-median  col-p5  top-8 share" for k in KINDS))
        say(f"{i + 1:5d} | " + " | ".join(
            f"{rec[k]['std_pcc']:.6f}  {rec[k]['std_rel']:.6f}  {rec[k]['col_med']:.6f}  {rec[k]['col_p5']:.6f}  "
            f"{rec[k]['top8']:.4f}" for k in KINDS))
    say()
    say("READING ('leaves' = the first block whose output is under the level; block 0 = the rows that enter block 1)")
    for k in KINDS:
        for key, name in (("std_pcc", "std PCC"), ("col_med", "col-median PCC")):
            f = []
            for lv in LEVELS:
                hit = next((r["block"] for r in rows if r[k][key] < lv), None)
                f.append(f"{lv}: {hit if hit is not None else 'none'}")
            say(f"  {k:5s} {name}: first block under " + ", ".join(f) + f"; after block 50: {rows[-1][k][key]:.6f}")
        rises = sorted(((rows[j][k]["std_rel"] - rows[j - 1][k]["std_rel"], rows[j]["block"]) for j in range(1, len(rows))),
                       reverse=True)[:5]
        say(f"  {k:5s} largest one-block rises of the std rel err: " + ", ".join(f"block {b} (+{v:.4f})" for v, b in rises))
    txt.write_text("\n".join(lines) + "\n")
    pathlib.Path(str(txt) + ".json").write_text(json.dumps({"rows": rows, "spans": spans}, indent=1) + "\n")
    print(f"FEAT1182 ok: {txt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
