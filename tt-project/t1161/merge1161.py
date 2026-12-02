"""t1161: how our port folds the LightX2V adapter into the bf16 weights, against the exact sum the authors' code
computes (W x + alpha / rank * B (A x), fp32, unmerged). No forward; one target at a time.

Per target: |delta| / |W|; the rounding error of the port's merge (pipeline_minimax_h3_turbo.py: fp32 sum, stochastic
rounding to bf16, one generator seeded 0, targets in sorted order) and of round-to-nearest, each as a share of |delta|;
the share of weights each rounding moves off the checkpoint's value.

usage: cd <a folder that is none of the downloaded trees> && python -I merge1161.py [<out json>]
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

torch.set_grad_enabled(False)
torch.set_num_threads(4)
MODEL = Path("/home/smarton/models/minimax-h3/transformer")
ADAPTER = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"


def round_bf16_stochastic(tensor, generator):  # the port's, verbatim
    bits = tensor.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=generator)
    return ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)


index = json.loads((MODEL / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
rows = []
with safe_open(ADAPTER, framework="pt", device="cpu") as handle:
    alpha = float((handle.metadata() or {})["alpha"])
    plan = {}
    for key in handle.keys():
        module, tail = key.split(".lora_")
        plan.setdefault(module, {})[tail[0]] = key
    generator = torch.Generator().manual_seed(0)
    for module in sorted(plan):
        a, b = (handle.get_tensor(plan[module][k]).float() for k in "AB")
        with safe_open(MODEL / index[f"{module}.weight"], framework="pt", device="cpu") as shard:
            stored = shard.get_tensor(f"{module}.weight")
        assert stored.dtype == torch.bfloat16, stored.dtype
        w = stored.float()
        delta = (alpha / a.shape[0]) * (b @ a)
        exact = w + delta
        port = round_bf16_stochastic(exact, generator).float()
        nearest = exact.to(torch.bfloat16).float()
        dn = float(delta.double().norm())
        rows.append(dict(
            module=module, shape=list(w.shape), delta_over_w=dn / float(w.double().norm()),
            port_error_over_delta=float((port - exact).double().norm()) / dn,
            nearest_error_over_delta=float((nearest - exact).double().norm()) / dn,
            nearest_kept_delta=float(((nearest - w).double() * delta.double()).sum()) / dn ** 2,
            port_kept_delta=float(((port - w).double() * delta.double()).sum()) / dn ** 2,
            port_moved=float((port != w).float().mean()), nearest_moved=float((nearest != w).float().mean()),
        ))
        if len(rows) % 26 == 1:
            print(json.dumps(rows[-1]), flush=True)


def col(name, rows):
    v = torch.tensor([r[name] for r in rows], dtype=torch.float64)
    return f"median {float(v.median()):.4g}, min {float(v.min()):.4g}, max {float(v.max()):.4g}"


kinds = {}
for r in rows:
    kinds.setdefault(("refiner " if r["module"].startswith("token_refiner") else "blocks ")
                     + r["module"].split(".", 2)[2], []).append(r)
print(f"{len(rows)} targets, alpha / rank {alpha / 128:g}")
for kind, group in sorted(kinds.items()):
    print(f"{kind} ({len(group)} targets, {group[0]['shape']})")
    for name in ("delta_over_w", "port_error_over_delta", "nearest_error_over_delta", "port_kept_delta",
                 "nearest_kept_delta", "port_moved", "nearest_moved"):
        print(f"  {name:26s} {col(name, group)}")
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
