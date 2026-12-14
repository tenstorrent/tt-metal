"""t1917: per-forward rows of a run against the authors' float32 CPU run (forwardNN.pt of ref1542.py).

cmp1917.py --cpu DIR --out DIR --arm NAME [--passes free,fed,fedc] [--ref-final FILE]
The run's files are <out>/<pass>-<arm>.pt (drive1917.py): x[k] rows held before forward k, v[k] the model output of
forward k, final / finala the rows handed to the decodes. Pass first (first-<arm>.pt) is free under the capture-first
set-up and reads as free does. Figures: PCC (mean removed) and rel RMS = |a - ref| / |ref|,
whole and by latent frame spans 0, 1-11, 12-42, 43-70, 71 of 72 (scaled for other lengths); sound by the same shares.
The CPU run steps x_{k+1} = x_k + (s_k - s_{k+1}) v_k; a device output of the other sign is flipped for rel (said so).
"""

import argparse
import json
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--cpu", required=True)
p.add_argument("--out", required=True)
p.add_argument("--arm", required=True)
p.add_argument("--passes", default="free")
p.add_argument("--asigma", default="1.0,0.9,0.75,0.5,0.0")
a = p.parse_args()
C, O = Path(a.cpu), Path(a.out)
ld = lambda f: torch.load(f, map_location="cpu", weights_only=True)  # noqa: E731
cpu = [ld(C / f"forward{k:02d}.pt") for k in range(4)]
final = ld(C / "final-latent-video.pt").float().reshape(-1, cpu[0]["x"].shape[-1])
nc = cpu[0]["x"].shape[1] - final.shape[0]
asig = [float(s) for s in a.asigma.split(",")]
cx = [c["x"][0][nc:].float() for c in cpu]
cv = [c["v"][0][nc:].float() for c in cpu]
cxa = [c["xa"][0].float() for c in cpu]
cva = [c["va"][0].float() for c in cpu]
lat = {1: cx[1], 2: cx[2], 3: cx[3], 4: final}  # the CPU run's latent after forward k
lata = {1: cxa[1], 2: cxa[2], 3: cxa[3], 4: cxa[3] + (asig[3] - asig[4]) * cva[3]}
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


def row(tag, x, r, nlf, sign=1.0):
    x = x.float() * sign
    n = min(x.shape[0], r.shape[0])
    x, r = x[:n], r[:n]
    per = n / nlf
    cells = [f"{pcc(x, r):.4f}/{rel(x, r):.3f}"]
    for s, e in spans(nlf):
        i, j = int(round(s * per)), int(round(e * per))
        cells.append(f"{pcc(x[i:j], r[i:j]):.4f}/{rel(x[i:j], r[i:j]):.3f}")
    line = f"{tag:44s} " + "  ".join(cells)
    lines.append(line)
    print(line)
    return pcc(x, r)


def say(s):
    lines.append(s)
    print(s)


say(f"cmp1917 arm {a.arm} cpu {C} nc {nc} rows {final.shape[0]}")
say(f"cpu self-check: final against x3 + 0.8 v3: rel {rel(cx[3] + 0.8 * cv[3], final):.2e}")
for ps in a.passes.split(","):
    f = O / f"{ps}-{a.arm}.pt"
    if not f.exists():
        say(f"pass {ps}: no file {f.name}")
        continue
    rec = torch.load(f, map_location="cpu", weights_only=False)
    nlf = int(rec.get("final_info", {}).get("nlf", 72))
    x, v, xa, va = rec["x"], rec["v"], rec["xa"], rec["va"]
    say(f"== pass {ps}: forwards {len(v)} latent frames {nlf}; cells: whole, then spans {spans(nlf)} as PCC/rel RMS")
    if "setup" in rec or "prompt_len" in rec:
        say(f"set-up {rec.get('setup')}; prompt rows {rec.get('prompt_len')}")
    if nc and "cond" in rec:
        say(f"condition rows against the CPU's: PCC {pcc(rec['cond'].float(), cpu[0]['x'][0][:nc].float()):.6f}")
    row(f"{ps} video noise (input of forward 1)", x[0], cx[0], nlf)
    row(f"{ps} sound noise (input of forward 1)", xa[0], cxa[0], nlf)
    sv = 1.0 if pcc(v[0].float(), cv[0]) >= 0 else -1.0
    sa = 1.0 if pcc(va[0].float(), cva[0]) >= 0 else -1.0
    say(f"sign of the device's model output against the CPU's: video {sv:+.0f} sound {sa:+.0f}")
    for k in range(len(v)):
        what = "own input" if ps in ("free", "first") else "CPU input"
        row(f"{ps} video model output of forward {k + 1} ({what})", v[k], cv[k], nlf, sv)
        after = x[k + 1] if k + 1 < len(x) else rec.get("final")
        if after is not None:
            row(f"{ps} video latent after forward {k + 1}", after, lat[k + 1], nlf)
    for k in range(len(va)):
        row(f"{ps} sound model output of forward {k + 1}", va[k], cva[k], nlf, sa)
        after = xa[k + 1] if k + 1 < len(xa) else rec.get("finala")
        if after is not None:
            row(f"{ps} sound latent after forward {k + 1}", after, lata[k + 1], nlf)
(O / f"cmp-{a.arm}.txt").write_text("\n".join(lines) + "\n")
print(json.dumps({"wrote": str(O / f"cmp-{a.arm}.txt")}))
