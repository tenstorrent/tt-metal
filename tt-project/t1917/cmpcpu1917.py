#!/usr/bin/env python3
"""Task 1917: the authors' half-precision run against their fp32 run, forward by forward (both from ref1917.py).

cmpcpu1917.py --ref <fp32 folder> --half <half-precision folder> [--dev <device pass file> --dev-tag <word>] [--out F]

For each forwardNN.pt both folders have: the model output (video target rows, sound) and the forward's input, as
PCC/rel RMS over the whole and over latent frames 0 / 1-11 / 12-42 / 43-70 / 71 (scaled to the clip's latent frames).
The half-precision run is free-running: only forward 1 has the same input as the fp32 run. With --dev: the device's
forward 1 (a pass file of drive1917.py, forward 1 starts from the same noise) against the half-precision forward 1
and against the fp32 one. Reads only; CPU only.
"""
import argparse
import json
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--ref", required=True)
p.add_argument("--half")  # absent: only the device rows against the fp32 run (run 7547, R4 before its twin)
p.add_argument("--cond-rows")  # condition rows ahead of the target: a number, or "dev" = rows minus the device pass file's; absent: found from the final latent
p.add_argument("--dev")
p.add_argument("--dev-tag", default="device")
p.add_argument("--rows-per-frame", type=int, default=1008)
p.add_argument("--out")
a = p.parse_args()
R, H = Path(a.ref), Path(a.half) if a.half else None
ld = lambda f: torch.load(f, map_location="cpu", weights_only=True)  # noqa: E731
lines = []


def pcc(x, r):
    x, r = x.double().flatten(), r.double().flatten()
    x, r = x - x.mean(), r - r.mean()
    return float((x * r).sum() / (x.norm() * r.norm() + 1e-30))


def rel(x, r):
    return float((x.double() - r.double()).norm() / (r.double().norm() + 1e-30))


def spans(n):
    q = lambda f: round(n * f / 72)  # noqa: E731
    return [(0, 1), (1, q(12)), (q(12), q(43)), (q(43), n - 1), (n - 1, n)]


def row(tag, x, r, nlf=None):
    x, r = x.float(), r.float()
    n = min(x.shape[0], r.shape[0])
    x, r = x[:n], r[:n]
    cells = [f"{pcc(x, r):.4f}/{rel(x, r):.3f}"]
    if nlf:
        per = n / nlf
        for s, e in spans(nlf):
            i, j = int(round(s * per)), int(round(e * per))
            cells.append(f"{pcc(x[i:j], r[i:j]):.4f}/{rel(x[i:j], r[i:j]):.3f}")
    line = f"{tag:52s} " + "  ".join(cells)
    lines.append(line)
    print(line)


def say(s):
    lines.append(s)
    print(s)


first = ld(R / "forward00.pt")
rows = first["x"].shape[1]
nlf = None
for nc in (0, 2 * a.rows_per_frame, a.rows_per_frame):  # condition rows ahead of the target: none, two pictures, one
    if (rows - nc) % a.rows_per_frame == 0 and nc < rows:
        nlf = (rows - nc) // a.rows_per_frame
        if (R / "final-latent-video.pt").exists():
            fin = ld(R / "final-latent-video.pt")
            if fin.numel() // first["x"].shape[-1] != rows - nc:
                continue
        break
if a.cond_rows:
    nc = rows - torch.load(a.dev, map_location="cpu", weights_only=False)["x"][0].shape[0] if a.cond_rows == "dev" else int(a.cond_rows)
    assert 0 <= nc < rows and (rows - nc) % a.rows_per_frame == 0, (rows, nc)
    nlf = (rows - nc) // a.rows_per_frame
say(f"cmpcpu1917 fp32 {R} half {H}: rows {rows}, condition rows {nc}, latent frames {nlf}")
say(f"cells: whole, then latent-frame spans {spans(nlf)} as PCC/rel RMS; reference = the fp32 run")
done = 0
for k in range(8):
    fr, fh = R / f"forward{k:02d}.pt", (H or R) / f"forward{k:02d}.pt"
    if not (fr.exists() and (H is None or fh.exists())):
        break
    if H is None:
        done += 1
        continue
    r, h = ld(fr), ld(fh)
    same = "the same input" if k == 0 else "its own input (free-running)"
    say(f"== forward {k + 1}: timestep fp32 {float(r['timestep'].flatten()[0]):.5f} half {float(h['timestep'].flatten()[0]):.5f}; half ran on {same}")
    if nc:
        row(f"half condition rows, input of forward {k + 1}", h["x"][0][:nc], r["x"][0][:nc])
    row(f"half video input of forward {k + 1}", h["x"][0][nc:], r["x"][0][nc:], nlf)
    row(f"half sound input of forward {k + 1}", h["xa"][0], r["xa"][0])
    row(f"half video model output of forward {k + 1}", h["v"][0][nc:], r["v"][0][nc:], nlf)
    row(f"half sound model output of forward {k + 1}", h["va"][0], r["va"][0])
    done += 1
if H is not None and (R / "final-latent-video.pt").exists() and (H / "final-latent-video.pt").exists():
    c = first["x"].shape[-1]
    row("half final video latent", ld(H / "final-latent-video.pt").reshape(-1, c), ld(R / "final-latent-video.pt").reshape(-1, c), nlf)
if a.dev and done:
    rec = torch.load(a.dev, map_location="cpu", weights_only=False)
    r, h = ld(R / "forward00.pt"), ld((H or R) / "forward00.pt")
    dv, dva = rec["v"][0].float(), rec["va"][0].float()
    sv = 1.0 if pcc(dv, r["v"][0][nc:].float()) >= 0 else -1.0
    sa = 1.0 if pcc(dva, r["va"][0].float()) >= 0 else -1.0
    say(f"== {a.dev_tag} forward 1 ({Path(a.dev).name}; sign video {sv:+.0f} sound {sa:+.0f})")
    row(f"{a.dev_tag} video noise against the fp32 run's", rec["x"][0], r["x"][0][nc:], nlf)
    row(f"{a.dev_tag} video output of forward 1 against fp32", dv * sv, r["v"][0][nc:], nlf)
    if H is not None:
        row(f"{a.dev_tag} video output of forward 1 against half", dv * sv, h["v"][0][nc:], nlf)
    row(f"{a.dev_tag} sound output of forward 1 against fp32", dva * sa, r["va"][0])
    if H is not None:
        row(f"{a.dev_tag} sound output of forward 1 against half", dva * sa, h["va"][0])
if a.out:
    Path(a.out).write_text("\n".join(lines) + "\n")
print(json.dumps({"forwards": done, "wrote": a.out}))
