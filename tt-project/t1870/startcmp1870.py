# t1870: the start of the CONSTRUCTED CPU reference (ref1870.py: start-rows.pt, the input of forward 1) against the
# device job's start rows (drive1870.py: start-video.npy, start-audio.npy, meta.json). Rows on both sides:
# [condition | target]; video condition = the two anchored pictures (first, last), audio condition = the voice.
# Target rows are the start noise and must be bit-equal; condition rows come from each side's own VAE encode.
#   <venv>/bin/python -I startcmp1870.py --dev <device dump folder> --ref <folder with start-rows.pt> [--out <json>]
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--dev", required=True)
p.add_argument("--ref", required=True)
p.add_argument("--out", default=None)
a = p.parse_args()
meta = json.loads((Path(a.dev) / "meta.json").read_text())
den = meta["denoise"][0]
ref = torch.load(Path(a.ref) / "start-rows.pt", map_location="cpu", weights_only=True)
res, bad = {"dev": a.dev, "ref": a.ref, "ref_is": "constructed CPU reference (ref1870.py), not a run of the authors' release"}, []


def stats(dev, got):
    x, y = dev.astype(np.float64).ravel(), got.astype(np.float64).ravel()
    diff = x - y
    return dict(rows=int(dev.shape[0]), bit_equal=bool(np.array_equal(dev, got)), max_abs=float(np.abs(diff).max()),
                cos=float(x @ y) / math.sqrt(float(x @ x) * float(y @ y)),
                rel_l2=math.sqrt(float(diff @ diff) / float(y @ y)))


for key, name, cond in (("x", "start-video.npy", int(den["cond_video_rows"])), ("xa", "start-audio.npy", int(den["cond_audio_rows"]))):
    dev = np.load(Path(a.dev) / name, allow_pickle=False)
    dev = dev.reshape(-1, dev.shape[-1])
    got = ref[key].float().numpy()
    got = np.ascontiguousarray(got.reshape(-1, got.shape[-1]))
    if dev.shape != got.shape:
        bad.append(f"{key}: device rows {dev.shape}, reference rows {got.shape}")
        continue
    parts = {"target (start noise)": (cond, dev.shape[0])}
    if key == "x":
        parts.update({"first picture": (0, cond // 2), "last picture": (cond // 2, cond)})
    else:
        parts["voice"] = (0, cond)
    for part, (lo, hi) in parts.items():
        s = stats(dev[lo:hi], got[lo:hi])
        res[f"{key} {part}"] = s
        print(f"START {key} {part}: rows {s['rows']}, bit-equal {s['bit_equal']}, max abs {s['max_abs']:.6g}, "
              f"cos {s['cos']:.6f}, rel L2 {s['rel_l2']:.6f}", flush=True)
        if part.startswith("target") and not s["bit_equal"]:
            bad.append(f"{key}: the start noise (target rows) is not bit-equal")
# time levels of forward 1: the pairs the reference hands its transformer against the device's levels
levels = (den.get("levels") or [{}])[0]
want = sorted({(float(np.float32(v[0])), float(np.float32(v[1]))) for v in levels.values()})
have = None
if ref.get("timestep") is not None and ref.get("r") is not None:
    have = sorted({(float(t), float(r)) for t, r in zip(ref["timestep"].flatten().tolist(), ref["r"].flatten().tolist())})
res["levels forward 1"] = dict(device=want, reference=have, equal=have == want)
print(f"LEVELS forward 1 (timestep, r): device {want}; reference {have}; equal {have == want}", flush=True)
if have != want:
    bad.append("the time levels of forward 1 differ")
res["errors"] = bad
for e in bad:
    print(f"ERROR {e}", flush=True)
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
sys.exit(1 if bad else 0)
