#!/usr/bin/env python
"""t915: the side-by-side sheet. Our decoder's frames beside Sol-H3-VAE's for the same latents, with 2x crops,
the first-pass numbers of results.jsonl (last row per tag) and the VBench lines of --vb-dir when they are there.

  sheet915.py --results results.jsonl --out SHEET_DIR [--mp4-dir DIR] [--vb-dir DIR] [--crops]
"""
import argparse
import glob
import html
import json
import os
import shutil

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mp4-dir", default="")
ap.add_argument("--vb-dir", default="")
ap.add_argument("--crops", action="store_true", help="include the cropped smoke rows")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rows = {}
for line in open(args.results):
    if line.strip():
        r = json.loads(line)
        if bool(r.get("crop")) == args.crops:
            rows[r["tag"]] = r


def rgb(frame, h, w):
    flat = np.asarray(frame).reshape(-1).astype(np.float32)
    m = h * w
    up = lambda c: np.repeat(np.repeat(c.reshape(h // 2, w // 2), 2, 0), 2, 1)
    y = (flat[:m].reshape(h, w) - 16) / 219
    cb, cr = (up(flat[m : m + m // 4]) - 128) / 224, (up(flat[m + m // 4 :]) - 128) / 224
    r, b = y + 1.402 * cr, y + 1.772 * cb
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return (np.clip(np.stack([r, g, b], -1), 0, 1) * 255 + 0.5).astype(np.uint8)


def block_pick(score, size, stride):
    best, at = -1.0, (0, 0)
    for y in range(0, score.shape[0] - size + 1, stride):
        for x in range(0, score.shape[1] - size + 1, stride):
            s = float(score[y : y + size, x : x + size].mean())
            if s > best:
                best, at = s, (y, x)
    return at


vb = {}
if args.vb_dir:
    for path in glob.glob(os.path.join(args.vb_dir, "*.vb.log")):
        for line in open(path, errors="replace"):
            if line.startswith("VB "):
                try:
                    vb[os.path.basename(path)[: -len(".vb.log")]] = json.loads(line[3:])
                except ValueError:
                    pass

out = ["<!doctype html><meta charset='utf-8'><title>Sol-H3-VAE beside our H3 decoder (task 915)</title>",
       "<style>body{font:14px sans-serif;margin:20px;max-width:1500px}img{max-width:100%;image-rendering:pixelated}"
       "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #bbb;padding:3px 8px;text-align:right}"
       "th{background:#eee}.row{display:flex;gap:6px;margin:4px 0}.row div{flex:1}h2{margin-top:32px}</style>",
       "<h1>Sol-H3-VAE (NVIDIA's distilled decoder) beside the H3 decoder we run</h1>",
       "<p>Same saved latents (10Eros-Max, 1344x768, 4 forwards, task 792's clips). Left: our decoder on the chips "
       "(tile overlap 64, the default). Right: Sol-H3-VAE's reference engine in PyTorch on CPU, fp32, whole clip at once. "
       "The 6 s rows decode the first 47 latents of the same clips and compare the first 153 frames, which are the frames "
       "our decoder gives for that shorter latent. Third picture: luma difference times 8. Crops are 2x, nearest pixel. "
       "PSNR and PCC are a first pass only: VBench and the look decide.</p>"]
head = ["clip", "frames", "PSNR all dB", "PSNR luma dB", "PSNR chroma dB", "worst frame luma dB", "PCC all", "mean |luma diff|",
        "block-edge step ratio ours", "block-edge step ratio Sol", "CPU decode s"]
out.append("<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>")
fmt = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
for tag, r in sorted(rows.items()):
    cells = [tag, str(r["frames_compared"]), fmt(r["psnr_all"]), fmt(r["psnr_luma"]), fmt(r["psnr_chroma"]),
             f"{fmt(r['psnr_luma_worst_frame'])} (frame {r['worst_frame']})", fmt(r["pcc_all"], 5), fmt(r["mean_abs_luma"]),
             fmt(r.get("block_edge_step_ratio_ours"), 3), fmt(r.get("block_edge_step_ratio_sol"), 3), fmt(r.get("decode_s"), 0)]
    out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
out.append("</table><p>Block-edge step ratio: mean luma change into frames 17, 34, ... (where a decode block starts) over the "
           "mean change between the other neighbouring frames. Near 1 means no flicker at block starts.</p>")
if vb:
    keys = sorted({k for v in vb.values() for k, x in v.items() if isinstance(x, (int, float))})
    out.append("<h2>VBench (same mp4 settings for both)</h2><table><tr><th>clip</th>" + "".join(f"<th>{html.escape(k)}</th>" for k in keys) + "</tr>")
    for name in sorted(vb):
        out.append(f"<tr><td>{html.escape(name)}</td>" + "".join(f"<td>{fmt(vb[name].get(k), 4) if isinstance(vb[name].get(k), (int, float)) else '-'}</td>" for k in keys) + "</tr>")
    out.append("</table>")
for tag, r in sorted(rows.items()):
    sol = np.load(r["planes"], mmap_mode="r")
    ours = np.load(r["planes"].replace(".npy", ".ours.npy") if r.get("crop") else r["ours"], mmap_mode="r")
    n = r["frames_compared"]
    h, w = sol.shape[1] * 2 // 3, sol.shape[2]
    per = r["psnr_luma_per_frame"]
    pts = " ".join(f"{10 + 880 * i / max(n - 1, 1):.1f},{130 - 4 * (p - 25):.1f}" for i, p in enumerate(per))
    out.append(f"<h2>{tag}</h2><p>Luma PSNR per frame (25 to 55 dB; grey lines every 17 frames, where a block starts):</p>"
               f"<svg width='900' height='140' style='border:1px solid #bbb'>"
               + "".join(f"<line x1='{10 + 880 * i / max(n - 1, 1):.1f}' y1='0' x2='{10 + 880 * i / max(n - 1, 1):.1f}' y2='140' stroke='#ddd'/>" for i in range(17, n, 17))
               + f"<polyline fill='none' stroke='#06c' points='{pts}'/></svg>")
    if args.mp4_dir and os.path.exists(os.path.join(args.mp4_dir, f"{tag}_sbs.mp4")):
        shutil.copyfile(os.path.join(args.mp4_dir, f"{tag}_sbs.mp4"), os.path.join(args.out, f"{tag}_sbs.mp4"))
        out.append(f"<p>Moving, ours left and Sol-H3-VAE right: <a href='{tag}_sbs.mp4'>{tag}_sbs.mp4</a></p>"
                   f"<video src='{tag}_sbs.mp4' controls loop muted style='max-width:100%'></video>")
    picks = sorted({0, min(17, n - 1), n // 2, r["worst_frame"], n - 1})
    size = min(192, h // 2, w // 2)
    for f in picks:
        a, b = rgb(ours[f], h, w), rgb(sol[f], h, w)
        d = np.abs(np.asarray(ours[f][:h], np.int16) - np.asarray(sol[f][:h], np.int16))
        names = []
        for name, img in (("ours", a), ("sol", b), ("diff8", np.clip(d * 8, 0, 255).astype(np.uint8))):
            names.append(f"{tag}_f{f:03d}_{name}.jpg")
            Image.fromarray(img).save(os.path.join(args.out, names[-1]), quality=95, subsampling=0)
        out.append(f"<h3>{tag}, frame {f} (luma PSNR {per[f]:.1f} dB)</h3><div class='row'>"
                   + "".join(f"<div>{lab}<br><a href='{nm}'><img src='{nm}'></a></div>" for lab, nm in zip(("ours", "Sol-H3-VAE", "luma difference x8"), names)) + "</div>")
        detail = np.abs(np.diff(np.asarray(ours[f][:h], np.float32), axis=1, prepend=0))
        spots = {"largest difference": block_pick(d.astype(np.float32), size, size // 2), "most detail": block_pick(detail, size, size // 2),
                 "centre": ((h - size) // 2, (w - size) // 2)}
        out.append("<div class='row'>")
        for lab, (y, x) in spots.items():
            for name, img in (("ours", a), ("sol", b)):
                nm = f"{tag}_f{f:03d}_{lab.split()[-1]}_{name}.png"
                Image.fromarray(img[y : y + size, x : x + size]).resize((2 * size, 2 * size), Image.NEAREST).save(os.path.join(args.out, nm))
                out.append(f"<div>{lab}, {'ours' if name == 'ours' else 'Sol-H3-VAE'} (x {x}, y {y})<br><img src='{nm}'></div>")
        out.append("</div>")
tmp = os.path.join(args.out, "index.html.tmp")
open(tmp, "w").write("\n".join(out) + "\n")
os.replace(tmp, os.path.join(args.out, "index.html"))
print(f"[t915] sheet: {os.path.join(args.out, 'index.html')} ({len(rows)} clips, {len(vb)} VBench lines)")
