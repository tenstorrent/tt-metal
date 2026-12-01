"""t1108 CPU check 2: unfold Mystic 0.25's 8-input AdaLN linears to main's 2688-input layout through the file's own
adaln_basis / adaln_mean and the base H3 time embedder, and measure the AdaLN output error against the served formula
(W8 @ lerp(adaln_t_table, t) + b8) at the timesteps the 4- and 8-forward jobs sample. python -I, through fasth3-cpu."""
import json, math, sys
import torch
from safetensors import safe_open

MYSTIC = "/home/sulphur/models/v1/v1tm025.safetensors"
BASE = "/home/smarton/models/minimax-h3/transformer"
torch.set_num_threads(4)
silu = torch.nn.functional.silu
bf16 = lambda v: v.to(torch.bfloat16).to(v.dtype)

with safe_open(MYSTIC, framework="pt", device="cpu") as h:
    table = h.get_tensor("adaln_t_table").double()
    basis = h.get_tensor("adaln_basis").double()
    mean = h.get_tensor("adaln_mean").double()
    blocks = {n: (h.get_tensor(f"{n}.linear.weight").double(), h.get_tensor(f"{n}.linear.bias").double())
              for n in ("blocks.0.adaln_proj", "blocks.25.adaln_proj", "blocks.49.adaln_proj", "final_layer.adaln_proj")}
wm = json.load(open(f"{BASE}/diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
def base(key):
    with safe_open(f"{BASE}/{wm[key]}", framework="pt", device="cpu") as h:
        return h.get_tensor(key)
L1, B1, L2, B2 = (base(f"time_embedder.{k}") for k in ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias"))
half = L1.shape[1] // 2
factor = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / half)
def x_of(t, dtype):
    emb = (t.to(dtype)[:, None] * factor.to(dtype)[None])
    e = torch.cat([emb.cos(), emb.sin()], dim=-1)
    return silu(silu(e @ L1.to(dtype).T + B1.to(dtype)) @ L2.to(dtype).T + B2.to(dtype))
def lerp_table(t):
    g = table.shape[0]; pos = t.double().clamp(0, 1) * (g - 1); i0 = pos.floor().long().clamp(max=g - 2)
    return torch.lerp(table[i0], table[i0 + 1], (pos - i0.double()).unsqueeze(-1))

G = table.shape[0]
tk = torch.arange(G, dtype=torch.float64) / (G - 1)
X = x_of(tk, torch.float64)
print("norms: mean", mean.norm().item(), "x(t) range of norm", X.norm(dim=1).min().item(), X.norm(dim=1).max().item(), "x-mean", (X - mean).norm(dim=1).min().item(), (X - mean).norm(dim=1).max().item())
C0 = (X - mean) @ basis.T
print("per column max |c - table| with P = basis:", [f"{v:.1e}" for v in (C0 - table).abs().max(dim=0).values], "table col max", [f"{v:.1e}" for v in table.abs().max(dim=0).values])
# affine 8x8 fit: table ~ C0 @ A^T + d
D = torch.cat([C0, torch.ones(G, 1, dtype=torch.float64)], dim=1)
sol = torch.linalg.lstsq(D, table).solution  # [9, 8]
A = sol[:8].T; d = sol[8]
fit = D @ sol
print("affine fit: max |fit - table|", (fit - table).abs().max().item(), "rel", ((fit - table).norm() / table.norm()).item(), "per col", [f"{v:.1e}" for v in (fit - table).abs().max(dim=0).values])
print("A diag", [round(float(v), 3) for v in A.diag()], "max offdiag", (A - torch.diag(A.diag())).abs().max().item(), "|A|", A.norm().item(), "d", [f"{v:.1e}" for v in d])
print("singular values of C0", [f"{v:.2e}" for v in torch.linalg.svdvals(C0 - C0.mean(0))])

def shift(s, sig): return s * sig / (1 + (s - 1) * sig)
ts = set()
for n in (5, 9):
    for s in (12.0, 3.0):
        sig = shift(s, torch.linspace(1, 0, n, dtype=torch.float64))
        for v in (1 - sig[:-1]).tolist(): ts.add(round(v, 9)); ts.add(round(max(v, 0.999), 9))
ts.add(1.0)
ts = torch.tensor(sorted(ts), dtype=torch.float64)
print("sampled timesteps", [round(v, 5) for v in ts.tolist()])
for name, P, off in (("P=basis", basis, torch.zeros(8, dtype=torch.float64)), ("P=A@basis+d", A @ basis, d)):
    for bname, (w8, b8) in blocks.items():
        want = lerp_table(ts) @ w8.T + b8                     # served formula
        Wf = w8 @ P                                           # [O, 2688]
        Wq = bf16(Wf.float()).double()
        bq = bf16((b8 + w8 @ off - Wq @ mean).float()).double()
        x64 = x_of(ts, torch.float64); x32 = x_of(ts, torch.float32).double(); xq = bf16(x_of(ts, torch.float32)).double()
        outs = {"exact": x64 @ Wf.T + (b8 + w8 @ off - Wf @ mean), "bf16 W,b; fp32 x": x32 @ Wq.T + bq, "bf16 W,b,x": xq @ Wq.T + bq}
        line = f"{name:12s} {bname:24s} |want| {want.norm(dim=1).mean().item():8.2f} |want-b8| {(want - b8).norm(dim=1).mean().item():8.2f}"
        for k, o in outs.items():
            e = (o - want)
            line += f" | {k}: rel {(e.norm() / want.norm()).item():.2e} rel-to-timepart {(e.norm() / (want - b8).norm()).item():.2e} max {e.abs().max().item():.2e}"
        print(line)
    print("  b' magnitude vs b8:", (blocks["blocks.0.adaln_proj"][1] - bf16((blocks["blocks.0.adaln_proj"][0] @ P).float()).double() @ mean).norm().item(), blocks["blocks.0.adaln_proj"][1].norm().item())
