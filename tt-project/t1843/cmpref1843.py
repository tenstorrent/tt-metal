"""cmpref1792.py A B: two renders of the authors' code (forwardNN.pt), A against B, per forward and on the latent after
the last forward: Pearson correlation and relative error of the video and audio velocity and of the forward's input.
Runs on the box with the render's Python (-I). Task 1792, run 7165: the authors' bf16 run against their float32 run."""
import json
import sys
from pathlib import Path

import torch


def st(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if a.shape != b.shape:
        return {"error": f"sizes differ: {a.numel()} against {b.numel()}"}
    ac, bc = a - a.mean(), b - b.mean()
    return {"pcc": round(float(ac @ bc / (ac.norm() * bc.norm() + 1e-30)), 6),
            "rel": round(float((a - b).norm() / (b.norm() + 1e-30)), 6)}


def after(f, kx, kv, j):
    r, t = f["r"].flatten().double(), f["timestep"].flatten().double()
    return f[kx].double() + (r[min(j, len(r) - 1)] - t[min(j, len(t) - 1)]) * f[kv].double()


A, B = Path(sys.argv[1]), Path(sys.argv[2])
i = first = 0 if (A / "forward00.pt").is_file() else 1  # the authors' files count from 0: "forward" 0 is forward 1
while (A / f"forward{i:02d}.pt").is_file() and (B / f"forward{i:02d}.pt").is_file():
    a = torch.load(A / f"forward{i:02d}.pt", map_location="cpu", weights_only=True)
    b = torch.load(B / f"forward{i:02d}.pt", map_location="cpu", weights_only=True)
    row = {"forward": i, "t": [round(float(s), 6) for s in b["timestep"].flatten()[:2]],
           "seconds": [round(float(f["seconds"]), 1) if "seconds" in f else None for f in (a, b)],
           "v": st(a["v"], b["v"]), "va": st(a["va"], b["va"]), "x_in": st(a["x"], b["x"]), "xa_in": st(a["xa"], b["xa"]),
           "x_after": st(after(a, "x", "v", 0), after(b, "x", "v", 0)),
           "xa_after": st(after(a, "xa", "va", 1), after(b, "xa", "va", 1))}
    print("CMPREF " + json.dumps(row), flush=True)
    i += 1
print(f"CMPREF_DONE forwards {i - first} A {A.name} B {B.name}")
