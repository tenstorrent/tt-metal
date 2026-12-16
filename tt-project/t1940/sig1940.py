#!/usr/bin/env python3
"""Task 1940: the sigma grids of the served ErosMax fast recipe (tree ba296b215de6), from the tree's own code.
usage: sig1940.py <low-step file> <comfy_h3-ba296.py> <sched-ba296.py> [forwards=3] [refine=1] [denoise=0.3]
Prints one JSON line: contract, nodes, video and audio sigmas of the small pass and of the refine pass."""
import importlib.util
import json
import struct
import sys

import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


f, hp, sp = sys.argv[1:4]
forwards = int(sys.argv[4]) if len(sys.argv) > 4 else 3
refine = int(sys.argv[5]) if len(sys.argv) > 5 else 1
denoise = float(sys.argv[6]) if len(sys.argv) > 6 else 0.3
with open(f, "rb") as fh:
    n = struct.unpack("<Q", fh.read(8))[0]
    meta = json.loads(fh.read(n)).get("__metadata__", {})
h3, sch = load(hp, "comfy_h3_ba296"), load(sp, "sched_ba296")
c = h3.pdd_contract(meta)
grid = int(c["pdd_steps"])
shifts = {"video": float(c.get("video_scheduler_shift", 12.0)), "audio": float(c.get("audio_scheduler_shift", 3.0))}
idx = h3.pdd_step_indices(c, forwards)
out = {"contract": {k: v for k, v in c.items()}, "shifts": shifts, "nodes": idx, "meta_keys": sorted(meta)}
for m in ("video", "audio"):
    nodes, _ = h3.pdd_plan(c, idx, shifts[m])
    s = nodes.to(torch.float32).clone()
    s[-1] = 0.0
    out[f"p1_{m}"] = [float(x) for x in s]
rs = sch.refine_sigmas(refine, denoise)[:-1]
full, _ = h3.pdd_plan(c, list(range(grid)), shifts["video"])
rn = (full[None, :] - rs[:, None]).abs().argmin(dim=1).tolist() + [grid]
out["refine_sigmas"] = [float(x) for x in rs]
out["refine_nodes"] = rn
for m in ("video", "audio"):
    nodes, _ = h3.pdd_plan(c, rn, shifts[m])
    out[f"p2_{m}"] = [float(x) for x in nodes.to(torch.float32)]
# the authors' grid (comfy/ldm/minimax/model.py pdd_grid): shifted uniform grid with its top at 1
ts = lambda u, s: s * u / (1 + (s - 1) * u)
out["comfy_grid_video_at_nodes"] = [ts((grid - k) / grid, shifts["video"]) for k in sorted(set(idx + rn))]
print(json.dumps(out))
