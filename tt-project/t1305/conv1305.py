"""Task 1305: the CPU reference's inputs of forward 1 as plain .npy files for the device arms cpu-text and cpu-both.

Reads task 1296's folder (read only) and job 574's stage saves (read only); writes cpu-prompt.npy (2288 x 5120),
cpu-tags.npy (2288) and cpu-enc.npy (2016 x 96: the CPU's clean picture latents, taken back out of the picture rows of
its forward-1 input, which are 0.999 x encode + 0.001 x noise). One tensor at a time. Usage: conv1305.py <out folder>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
REF = Path("/home/smarton/fasth3/data/t1296/ref/ex4-158-s44")
DEV = "/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44.st-%s.npy"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
info = {}


def put(name, x):
    tmp = OUT / f"{name}.tmp.npy"
    np.save(tmp, x)
    tmp.replace(OUT / f"{name}.npy")
    info[name] = {"shape": list(x.shape), "dtype": str(x.dtype), "sha256": hashlib.sha256(x.tobytes()).hexdigest()[:16]}


def rel(a, b):  # |a - b| / |b|
    return float(np.linalg.norm((a - b).astype(np.float64)) / np.linalg.norm(b.astype(np.float64)))


v = torch.load(REF / "text-state.pt", map_location="cpu", weights_only=False)["values"]
rows = np.ascontiguousarray(v["prompt_embeds"].float().numpy().reshape(-1, 5120))
tags = np.ascontiguousarray(v["text_token_tags"].long().numpy().reshape(-1))
assert rows.shape == (2288, 5120) and tags.shape == (2288,), (rows.shape, tags.shape)
put("cpu-prompt", rows)
put("cpu-tags", tags)
info["tags"] = {str(int(k)): int(n) for k, n in zip(*np.unique(tags, return_counts=True))}
dev = np.load(DEV % "prompt", allow_pickle=False).reshape(-1, 5120)[:2288]
info["prompt_rel_l2_device_vs_cpu"] = rel(dev, rows)  # FWD1-CHECK item 6 gives 0.715
del v, rows, dev

f0 = torch.load(REF / "forward00.pt", map_location="cpu", weights_only=False)
x = f0["x"].double().numpy().reshape(-1, 96)[:2016]
del f0
noise = np.load(DEV % "noise-condition", allow_pickle=False).astype(np.float64)
assert x.shape == noise.shape == (2016, 96), (x.shape, noise.shape)
enc = ((x - 0.001 * noise) / 0.999).astype(np.float32)
put("cpu-enc", enc)
back = (0.999 * enc.astype(np.float64) + 0.001 * noise).astype(np.float32)
info["enc_roundtrip_max_abs"] = float(np.abs(back - x.astype(np.float32)).max())
info["enc_rel_l2_device_vs_cpu"] = rel(np.load(DEV % "enc-video", allow_pickle=False), enc)  # FWD1-CHECK item 5 gives 0.057
info["in_rows_rel_l2_device_vs_cpu"] = rel(np.load(DEV % "in-video", allow_pickle=False)[:2016], x.astype(np.float32))
(OUT / "conv.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
