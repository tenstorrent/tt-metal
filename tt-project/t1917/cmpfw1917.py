"""task 1917: one forward's rows as the CPU runs deliver them: the authors' half-precision run and/or a device free
pass against the authors' fp32 run of the same job and noise.
cmpfw1917.py --ref DIR --k K [--half DIR] [--dev FILE] [--cond-rows N|dev]      (K counts from 0; CPU only, seconds)
Rows are PCC/rel RMS, whole and by latent-frame span; the last line `NOTE ...` holds the cells for a note.
From forward 2 on every run stands on its own input (free-running), so each row carries the input's cell too."""
import argparse
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--ref", required=True)
p.add_argument("--k", type=int, required=True)
p.add_argument("--half")
p.add_argument("--dev")
p.add_argument("--cond-rows")
p.add_argument("--rows-per-frame", type=int, default=1008)
a = p.parse_args()
R, H, k = Path(a.ref), (Path(a.half) if a.half else None), a.k
ld = lambda f: torch.load(f, map_location="cpu", weights_only=True)  # noqa: E731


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
            cells.append(f"{pcc(x[i:j], r[i:j]):.4f}")
    print(f"{tag:52s} " + "  ".join(cells))
    return cells


r = ld(R / f"forward{k:02d}.pt")
rows = r["x"].shape[1]
rec = torch.load(a.dev, map_location="cpu", weights_only=False) if a.dev else None
if a.cond_rows == "dev":
    nc = rows - rec["x"][0].shape[0]
elif a.cond_rows:
    nc = int(a.cond_rows)
else:
    nc = next(c for c in (2 * a.rows_per_frame, a.rows_per_frame, 0) if (rows - c) % a.rows_per_frame == 0)
    if (R / "final-latent-video.pt").exists():
        nc = rows - ld(R / "final-latent-video.pt").numel() // r["x"].shape[-1]
assert 0 <= nc < rows and (rows - nc) % a.rows_per_frame == 0, (rows, nc)
nlf = (rows - nc) // a.rows_per_frame
rx, rv, rxa, rva = r["x"][0][nc:], r["v"][0][nc:], r["xa"][0], r["va"][0]
print(f"cmpfw1917 forward {k + 1}: fp32 {R} half {H} device {a.dev}; rows {rows}, condition rows {nc}, latent frames {nlf}")
print(f"cells: whole PCC/rel RMS, then PCC by latent-frame span {spans(nlf)}; reference = the fp32 run; timestep {float(r['timestep'].flatten()[0]):.5f}")
note = []
if H is not None:
    h = ld(H / f"forward{k:02d}.pt")
    hx, hv, hxa, hva = h["x"][0][nc:], h["v"][0][nc:], h["xa"][0], h["va"][0]
    i = row(f"half video input of forward {k + 1}", hx, rx, nlf)
    o = row(f"half video model output of forward {k + 1}", hv, rv, nlf)
    ia = row(f"half sound input of forward {k + 1}", hxa, rxa)
    oa = row(f"half sound model output of forward {k + 1}", hva, rva)
    note.append(f"half precision against fp32: video input {i[0]}, video model output {o[0]} (by span {' '.join(o[1:])}); sound input {ia[0]}, output {oa[0]}.")
if rec is not None and k < len(rec["v"]):
    dx, dv, dxa, dva = rec["x"][k].float(), rec["v"][k].float(), rec["xa"][k].float(), rec["va"][k].float()
    f0 = ld(R / "forward00.pt")
    sv = 1.0 if pcc(rec["v"][0].float(), f0["v"][0][nc:].float()) >= 0 else -1.0
    sa = 1.0 if pcc(rec["va"][0].float(), f0["va"][0].float()) >= 0 else -1.0
    print(f"device pass {Path(a.dev).name}: sign of its model output against the CPU's: video {sv:+.0f} sound {sa:+.0f}")
    i = row(f"device video input of forward {k + 1}", dx, rx, nlf)
    o = row(f"device video model output of forward {k + 1}", dv * sv, rv, nlf)
    ia = row(f"device sound input of forward {k + 1}", dxa, rxa)
    oa = row(f"device sound model output of forward {k + 1}", dva * sa, rva)
    note.append(f"device against fp32: video input {i[0]}, video model output {o[0]} (by span {' '.join(o[1:])}); sound input {ia[0]}, output {oa[0]}.")
    if H is not None:
        o = row(f"device video model output of forward {k + 1} against half", dv * sv, hv, nlf)
        oa = row(f"device sound model output of forward {k + 1} against half", dva * sa, hva)
        note.append(f"device against half precision: video model output {o[0]}, sound {oa[0]}.")
if k == 3 and (R / "final-latent-video.pt").exists():  # the final latent the same three ways
    c = r["x"].shape[-1]
    rf = ld(R / "final-latent-video.pt").reshape(-1, c)
    hf = ld(H / "final-latent-video.pt").reshape(-1, c) if H is not None and (H / "final-latent-video.pt").exists() else None
    df = rec.get("final") if rec is not None else None
    df = df.float().reshape(-1, c) if df is not None else None
    fin = []
    if hf is not None:
        f = row("half final video latent", hf, rf, nlf)
        fin.append(f"half against fp32 {f[0]}")
    if df is not None:
        f = row("device final video latent", df, rf, nlf)
        fin.append(f"device against fp32 {f[0]}")
        if hf is not None:
            f = row("device final video latent against half", df, hf, nlf)
            fin.append(f"device against half {f[0]}")
    if fin:
        note.append("Final video latent (spans in the file): " + ", ".join(fin) + ".")
print("NOTE " + " ".join(note))
