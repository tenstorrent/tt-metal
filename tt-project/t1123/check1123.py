"""check1123.py <label>: on the CPU, the label's transformer file converted as the tree converts it, then the adapter's
deltas added with the tree's own merge code (pipeline_minimax_h3_turbo._read_safetensors: sorted order, bf16 results
rounded stochastically with generator seed 0). Prints which adapter keys the converted file lacks or holds at another
shape, and the sha256 of three merged tensors (first, middle and last target), which the device job's rig must repeat.
Started by run1123.sh with T1123_CPU=check1123.py under the job's environment; no device is opened.
"""

import hashlib
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as turbo

FILE, ADAPTER = os.environ["H3_TRANSFORMER_FILE"], os.environ["T1123_ADAPTER"]
OUT = os.environ.get("T1123_CHECK_OUT", "")


def sha(t):
    return hashlib.sha256(t.float().numpy().tobytes()).hexdigest()[:16]


t0 = time.time()
raw = load_file(FILE)
state = pm.comfy_h3.convert_comfy_state_dict(raw)
del raw
print(f"T1123 check: {FILE} converted, {len(state)} tensors, {time.time() - t0:.0f} s", flush=True)
time_keys = sorted(k for k in state if "time_embed" in k or k == pm.comfy_h3.CURVE_TABLE_KEY)
print("T1123 check: time keys of the converted file:", [(k, list(state[k].shape)) for k in time_keys][:8], flush=True)

host = turbo.HYPERFLOW_HOST_PREFIXES
missing, shape, merged, shas, host_keys = [], [], 0, {}, []
generator = torch.Generator().manual_seed(0)
keys = []
for key, delta in turbo.iter_h3_host_deltas(ADAPTER, ("",), scale=1.0):
    if key.startswith(host):
        host_keys.append((key, list(delta.shape), key in state))
        continue
    weight = state.get(key)
    if weight is None:
        missing.append(key)
        continue
    if weight.shape != delta.shape:
        shape.append((key, list(weight.shape), list(delta.shape)))
        continue
    before = sha(weight)
    if weight.dtype == torch.bfloat16:
        state[key] = turbo._round_bf16_stochastic(weight.float() + delta, generator)
    else:
        state[key] = weight + delta.to(weight.dtype)
    shas[key] = {"before": before, "after": sha(state[key]), "dtype": str(weight.dtype),
                 "delta_rms": round(float(delta.float().pow(2).mean().sqrt()), 6), "weight_rms": round(float(weight.float().pow(2).mean().sqrt()), 6)}
    keys.append(key)
    merged += 1
pick = [keys[0], keys[len(keys) // 2], keys[-1]] if keys else []
rec = {"label": sys.argv[1], "file": FILE, "adapter": ADAPTER, "merged": merged, "missing": missing[:20], "missing_n": len(missing),
       "shape_mismatch": shape[:20], "shape_mismatch_n": len(shape), "host_keys": host_keys,
       "picked": {k: shas[k] for k in pick}, "seconds": round(time.time() - t0)}
print("T1123 check result " + json.dumps(rec), flush=True)
if OUT:
    with open(OUT, "w") as f:
        json.dump({**rec, "all": shas}, f, indent=1)
