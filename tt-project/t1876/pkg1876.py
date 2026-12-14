#!/usr/bin/env python3
# FastH3 task 1876: pkg1876.py DUMP_DIR PKG_DIR
# Block-0 input package for the device's fed arm, from the authors' fp32 run's dump (blk1876.py):
#   token_refiner.pt, audio_proj_in.pt   the authors' fp32 outputs stored as bfloat16
#   x.pt                                 the run's video input [1, 33264, 96] float32 (inputs.pt hidden_states)
#   projWb.pt                            {W [C, 96], b [C]} float64: least squares of x -> proj_in.pt on every 8th
#                                        row, CHECKED on all rows; plus check_rows / check_values for mkproj1876.py
#   PKG.json                             shapes and the check numbers
# Exit 7 when the fit is not good on all rows (rel L2 > 1e-5): proj_in is then not a plain linear map of x.
import json
import os
import sys
from pathlib import Path

import torch

torch.set_num_threads(2)
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)


def load(path):
    try:
        v = torch.load(path, map_location="cpu")
    except Exception:  # noqa: BLE001
        v = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(v, (tuple, list)) and v and torch.is_tensor(v[0]):
        v = v[0]
    return v


def save(obj, name):
    torch.save(obj, str(dst / name) + ".tmp")
    os.replace(str(dst / name) + ".tmp", dst / name)


doc = {"task": 1876, "source": str(src), "files": {}}
for name in ("token_refiner", "audio_proj_in"):
    t = load(src / f"{name}.pt").detach()
    doc["files"][f"{name}.pt"] = {"shape": list(t.shape), "source_dtype": str(t.dtype), "stored": "bfloat16"}
    save(t.to(torch.bfloat16).contiguous(), f"{name}.pt")
    del t
x = load(src / "inputs.pt")["hidden_states"].detach().float().contiguous()
save(x, "x.pt")
doc["files"]["x.pt"] = {"shape": list(x.shape), "stored": "float32"}
pin = load(src / "proj_in.pt").detach()
doc["proj_in"] = {"shape": list(pin.shape), "dtype": str(pin.dtype)}
x2, y2 = x.reshape(-1, x.shape[-1]).double(), pin.reshape(-1, pin.shape[-1])
n, c = y2.shape
if x2.shape[0] != n:
    raise SystemExit(f"PKG1876 STOP: x has {x2.shape[0]} rows and proj_in {n}")
sel = torch.arange(0, n, 8)
a = torch.cat([x2[sel], torch.ones(sel.numel(), 1, dtype=torch.float64)], 1)
sol = torch.linalg.lstsq(a, y2[sel].double()).solution  # [97, C]
w, b = sol[:-1].T.contiguous(), sol[-1].contiguous()
num = {"all": 0.0, "first 1008": 0.0, "rest": 0.0}
den = dict(num)
worst = 0.0
for i in range(0, n, 2048):
    d = x2[i:i + 2048] @ w.T + b - y2[i:i + 2048].double()
    r = y2[i:i + 2048].double()
    worst = max(worst, float(d.abs().max()))
    k = torch.arange(i, i + d.shape[0])
    for tag, m in (("all", k >= 0), ("first 1008", k < 1008), ("rest", k >= 1008)):
        num[tag] += float((d[m] ** 2).sum())
        den[tag] += float((r[m] ** 2).sum())
rel = {t: (num[t] / den[t]) ** 0.5 if den[t] else None for t in num}
check_rows = torch.arange(0, n, 512)
save({"W": w, "b": b, "check_rows": check_rows, "check_values": y2[check_rows].float().clone(),
      "note": "proj_in = x @ W.T + b (float64 fit of the authors' fp32 proj_in.pt; task 1876)"}, "projWb.pt")
doc["projWb"] = {"W": list(w.shape), "b": list(b.shape), "dtype": "float64", "fit_rows": int(sel.numel()),
                 "checked_rows": n, "rel_l2": rel, "max_abs": worst, "proj_in_rms": (den["all"] / (n * c)) ** 0.5,
                 "x_rank": int(torch.linalg.matrix_rank(a)), "limit_rel_l2": 1e-5}
ok = rel["all"] is not None and rel["all"] <= 1e-5
doc["ok"] = ok
(dst / "PKG.json").write_text(json.dumps(doc, indent=1) + "\n")
print(f"PKG1876 {json.dumps(doc)[:1400]}")
sys.exit(0 if ok else 7)
