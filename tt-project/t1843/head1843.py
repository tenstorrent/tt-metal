#!/usr/bin/env python3
"""Flash forward 1: the authors' fp32 final heads (proj_out, audio_proj_out) applied to each side's saved norm_out.

  venv/bin/python -I head1843.py --root Q --weights W --out cmp/head-fp32 [--sides name=folder ...]

For each side (ours on the device, the authors' bf16, ours at HiFi4) and each head, against the authors' fp32:
  as run          the side's own head output
  fp32 head       the authors' fp32 head on the side's norm_out: the error that reaches the head, seen through an exact head
  head's own      the side's own head output against the fp32 head on the side's own norm_out
Rows: video 456: for proj_out, audio 100:456 for audio_proj_out. Saved dumps only, CPU only.
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="blk-text-s42-fp32")
ap.add_argument("--sides", nargs="*", default=["ours (device, as served)=dev-blocks", "authors' bf16=ref-text-s42-bf16",
                                               "ours, HiFi4 everywhere=dev-hifi4"])
a = ap.parse_args()
Q = Path(a.root)
ROWS = {"proj_out": ("video", slice(456, None)), "audio_proj_out": ("audio", slice(100, 456))}
L = []


def say(text):
    L.append(text)
    print(text, flush=True)


def load(folder, name):
    return torch.load(Q / folder / "blocks-f1" / f"{name}.pt", map_location="cpu", weights_only=True)


def err(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    rel = float((x - y).norm() / y.norm().clamp_min(1e-30) * 100)
    xc, yc = x - x.mean(), y - y.mean()
    return rel, float((xc @ yc) / (xc.norm() * yc.norm()).clamp_min(1e-30))


W = {}
with safe_open(str(Path(a.weights) / "diffusion_pytorch_model-00001-of-00006.safetensors"), "pt") as fh:
    for head in ROWS:
        W[head] = (fh.get_tensor(f"{head}.weight"), fh.get_tensor(f"{head}.bias"))
say("Flash forward 1 (text, seed 42, 4 s 1344x768): the authors' fp32 final heads on each side's saved norm_out")
say(f"head weights as stored: " + ", ".join(f"{h} {list(w.shape)} {w.dtype}" for h, (w, b) in W.items()))
base_n = load(a.base, "norm_out").float()
say("rel err % (PCC) against the authors' fp32 run; base folder " + a.base)
for head, (tag, rows) in ROWS.items():
    w, b = W[head][0].double(), W[head][1].double()
    base_out = load(a.base, head).float()[0, rows]
    chk = base_n[0, rows].double() @ w.t() + b
    r0, p0 = err(chk, base_out)
    say(f"-- {head}, {tag} rows; check: fp32 head on the fp32 norm_out against the fp32 dump {r0:.4f} % ({p0:.6f})")
    say("side | norm_out in | as run | fp32 head on its norm_out | head's own error")
    for side in a.sides:
        name, folder = side.split("=")
        try:
            n = load(folder, "norm_out").float()[0, rows]
            o = load(folder, head).float()[0, rows]
        except FileNotFoundError as exc:
            say(f"{name} | missing: {exc.filename}")
            continue
        exact = n.double() @ w.t() + b
        rn, pn = err(n, base_n[0, rows])
        ra, pa = err(o, base_out)
        re_, pe = err(exact, base_out)
        ro, po = err(o, exact)
        say(f"{name} | {rn:.2f} ({pn:.5f}) | {ra:.2f} ({pa:.5f}) | {re_:.2f} ({pe:.5f}) | {ro:.2f} ({po:.5f})")
Path(a.out + ".txt").write_text("\n".join(L) + "\n")
print("WROTE", a.out + ".txt", flush=True)
