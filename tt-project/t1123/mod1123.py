"""mod1123.py <pruned file> <out.json>: does a pruned ComfyUI H3 file (10Eros-Max and its fusions) still carry base
H3's time path? Host CPU, python -I, through fasth3-cpu; reads only the tensors it names.

A pruned file stores, in place of the time embedder, `adaln_t_table` [1025, 8], `adaln_basis` [8, 2688] and
`adaln_mean` [2688], and AdaLN linears with 8 inputs. If the file was pruned from base H3's own time path then
  A. silu(time_embedder(t)) of base H3  ==  adaln_mean + adaln_t_table(t) @ adaln_basis       (the curve)
  B. W_file [96768, 8]  ==  W_base [96768, 2688] @ adaln_basis.T,  b_file == b_base + W_base @ adaln_mean
up to bf16 rounding. Then base H3's time embedder and AdaLN linears can stand in for the file's (what the HyperFlow
adapter needs: its two-time blend leaves the curve's 8 dimensions). The numbers are relative Frobenius errors; a
second line gives the same error between W_base folded and itself rounded to bf16, as the rounding floor.

Result on v1n: A holds (0.6 %); B fails elementwise (rel 1.84-1.92) only because columns 4-7 of the file's AdaLN weights
are sign-flipped against the stored basis and carry almost none of the curve. modb1123.py compares the AdaLN outputs
instead: 3-4 % from base H3. Never quote B's numbers as a mismatch of the time path.
"""
import glob
import json
import math
import struct
import sys

import torch
from safetensors import safe_open

BASE = "/home/smarton/models/minimax-h3/transformer"
FILE, OUT = sys.argv[1], sys.argv[2]
BLOCKS = [0, 9, 24, 37, 49]


def header(path):
    with open(path, "rb") as f:
        return json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))


shards = {}
for path in sorted(glob.glob(f"{BASE}/*.safetensors")):
    for key in header(path):
        shards[key] = path


def base(key):
    with safe_open(shards[key], "pt") as f:
        return f.get_tensor(key).float()


def rel(a, b):
    return round(float((a - b).norm() / b.norm()), 5)


with safe_open(FILE, "pt") as f:
    keys = set(f.keys())
    table, basis, mean = (f.get_tensor(k).float() for k in ("adaln_t_table", "adaln_basis", "adaln_mean"))
    rec = {"file": FILE, "table": list(table.shape), "basis": list(basis.shape), "blocks": {}}

    # A. the curve at the table's own grid
    grid = table.shape[0]
    t = torch.arange(grid, dtype=torch.float32) / (grid - 1)
    half = 128
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None] * freqs[None]
    proj = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    hidden = torch.nn.functional.silu(proj @ base("time_embedder.linear_1.weight").T + base("time_embedder.linear_1.bias"))
    temb = hidden @ base("time_embedder.linear_2.weight").T + base("time_embedder.linear_2.bias")
    curve = torch.nn.functional.silu(temb)
    unfolded = mean + table @ basis
    rec["A_curve_rel_err"] = rel(unfolded, curve)
    rec["A_curve_rel_err_centered"] = rel(unfolded - mean, curve - mean)
    rec["A_basis_orthonormal_err"] = round(float((basis @ basis.T - torch.eye(basis.shape[0])).abs().max()), 5)
    # how much of the centred curve the 8 dimensions hold at all (projection of base H3's curve on the basis)
    proj8 = (curve - mean) @ torch.linalg.pinv(basis)
    rec["A_base_curve_outside_basis"] = rel(mean + proj8 @ basis, curve)
    rec["A_table_vs_projected_base"] = rel(table, proj8)
    print("T1123 mod A", json.dumps({k: v for k, v in rec.items() if k.startswith("A_")}), flush=True)

    # B. the AdaLN linears
    names = [(f"blocks.{i}.adaln_proj.linear", f"transformer_blocks.{i}.adaln_proj.linear") for i in BLOCKS]
    names.append(("final_layer.adaln_proj.linear", "norm_out.linear"))
    for comfy, ours in names:
        if comfy + ".weight" not in keys or ours + ".weight" not in shards:
            rec["blocks"][comfy] = "missing"
            continue
        w_file, b_file = f.get_tensor(comfy + ".weight").float(), f.get_tensor(comfy + ".bias").float()
        w_base, b_base = base(ours + ".weight"), base(ours + ".bias")
        folded_w, folded_b = w_base @ basis.T, b_base + w_base @ mean
        floor_w = rel(folded_w.to(torch.bfloat16).float(), folded_w)
        rec["blocks"][comfy] = {
            "weight_rel_err": rel(w_file, folded_w), "bias_rel_err": rel(b_file, folded_b), "bf16_floor": floor_w,
            "weight_rms": round(float(w_file.pow(2).mean().sqrt()), 6), "shape": list(w_file.shape),
        }
        print("T1123 mod B", comfy, json.dumps(rec["blocks"][comfy]), flush=True)

with open(OUT, "w") as f:
    json.dump(rec, f, indent=1)
print("T1123 mod done " + OUT, flush=True)
