"""t1108 CPU check: does the base H3 time embedder (main's own formula) reproduce Mystic 0.25's adaln_t_table
through adaln_basis / adaln_mean? Reads a few tensors only. Run with python -I through fasth3-cpu."""
import json, math, sys
import torch
from safetensors import safe_open

MYSTIC = "/home/sulphur/models/v1/v1tm025.safetensors"
BASE = "/home/smarton/models/minimax-h3/transformer"
torch.set_num_threads(4)

with safe_open(MYSTIC, framework="pt", device="cpu") as h:
    table = h.get_tensor("adaln_t_table").double()
    basis = h.get_tensor("adaln_basis").double()
    mean = h.get_tensor("adaln_mean").double()
    w8 = h.get_tensor("blocks.0.adaln_proj.linear.weight").double()
    b8 = h.get_tensor("blocks.0.adaln_proj.linear.bias").double()
    meta = h.metadata() or {}
print("meta keys", sorted(meta)[:20])
print("table", tuple(table.shape), "basis", tuple(basis.shape), "mean", tuple(mean.shape), "w8", tuple(w8.shape))
g = basis @ basis.T
print("basis gram diag", [round(float(x), 4) for x in g.diag()], "offdiag max", float((g - torch.diag(g.diag())).abs().max()))

wm = json.load(open(f"{BASE}/diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
def base(key):
    with safe_open(f"{BASE}/{wm[key]}", framework="pt", device="cpu") as h:
        return h.get_tensor(key)
L1, B1, L2, B2 = (base(f"time_embedder.{k}") for k in ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias"))
print("time embedder", tuple(L1.shape), L1.dtype, tuple(L2.shape), L2.dtype)
wfull = base("transformer_blocks.0.adaln_proj.linear.weight")
bfull = base("transformer_blocks.0.adaln_proj.linear.bias")
print("base adaln", tuple(wfull.shape), wfull.dtype)

half = L1.shape[1] // 2
factor = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / half)
silu = torch.nn.functional.silu
def x_of(t, scale, dtype=torch.float64):
    emb = (scale * t.double()[:, None] * factor[None]).to(dtype)
    e = torch.cat([emb.cos(), emb.sin()], dim=-1)
    temb = silu(e @ L1.to(dtype).T + B1.to(dtype)) @ L2.to(dtype).T + B2.to(dtype)
    return silu(temb)

G = table.shape[0]
tk = torch.arange(G, dtype=torch.float64) / (G - 1)
for scale in (1.0, 1000.0):
    for flip in (False, True):
        t = 1 - tk if flip else tk
        x = x_of(t, scale)
        c = (x - mean) @ basis.T
        err = (c - table).abs().max().item()
        rel = ((c - table).norm() / table.norm()).item()
        resid = ((x - mean) - c @ basis).norm() / (x - mean).norm()
        print(f"scale {scale:6.0f} flip {flip}: max |c - table| {err:.3e} rel {rel:.3e}; share of (x-mean) outside the basis {resid.item():.3e}")
print("table range", float(table.min()), float(table.max()), "row 0", [round(float(v), 4) for v in table[0]], "row -1", [round(float(v), 4) for v in table[-1]])
# pruned weights against the base model's: w8 ?= wfull @ basis^T, b8 ?= bfull + wfull @ mean
wf = wfull.double(); p = wf @ basis.T
print("w8 vs base wfull@basis^T: rel", ((p - w8).norm() / w8.norm()).item(), "b8 vs bfull + wfull@mean: rel", ((bfull.double() + wf @ mean - b8).norm() / b8.norm()).item())
