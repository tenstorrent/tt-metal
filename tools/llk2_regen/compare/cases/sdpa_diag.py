# Usage: python sdpa_diag.py SAVED.pt SEED QSHAPE KVSHAPE [LOGICAL]   (where 1.0 (a) and 2.0 (b) differ; both vs an fp32 golden)
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmp_inputs import generate

d = torch.load(sys.argv[1])
seed = int(sys.argv[2])
qs = [int(x) for x in sys.argv[3].split("x")]
ks = [int(x) for x in sys.argv[4].split("x")]
logical = int(sys.argv[5]) if len(sys.argv) > 5 else None
a, b = d["a"], d["b"]
while isinstance(a, (list, tuple)):
    a = a[-1] if isinstance(a, tuple) else a[0]
while isinstance(b, (list, tuple)):
    b = b[-1] if isinstance(b, tuple) else b[0]
q, k, v = (generate({"shape": s, "dist": "activation"}, seed, i).bfloat16().float() for i, s in enumerate([qs, ks, ks]))
if logical:
    for t in (q, k, v):
        t[:, :, logical:, :] = 0
    g = torch.nn.functional.scaled_dot_product_attention(q[:, :, :logical], k[:, :, :logical], v[:, :, :logical])
    a, b = a[:, :, :logical], b[:, :, :logical]
else:
    g = torch.nn.functional.scaled_dot_product_attention(q, k, v)
rms = a.pow(2).mean().sqrt()
for name, x in (("a(1.0)", a), ("b(2.0)", b)):
    e = (x - g).abs()
    print(
        f"{name} vs golden: max_abs {e.max():.5f} mean_abs {e.mean():.6f} max_rel {(e / g.abs().clamp(min=0.01 * rms)).max():.4f}"
    )
e = (a - b).abs()
print(f"a vs b: max_abs {e.max():.5f} mean {e.mean():.6f}")
# per 32-row tile and per head
er = e.amax(dim=-1)  # [1,H,S]
H, S = er.shape[1], er.shape[2]
rt = er.reshape(H, S // 32, 32).amax(-1)
print("per head max:", [f"{x:.4f}" for x in rt.amax(-1).tolist()])
print("per row-tile max (head 0):", [f"{x:.4f}" for x in rt[0].tolist()][:64])
print("row-tile mod 8 (q chunk pos) max:", [f"{rt[:, i::8].max():.4f}" for i in range(8)])
ec = e.amax(dim=(0, 1, 2))
print("per col-tile max:", [f"{ec[i*32:(i+1)*32].max():.4f}" for i in range(ec.numel() // 32)])
i = torch.argmax(e)
idx = torch.unravel_index(i, e.shape)
print("worst", [int(x) for x in idx], "a", a[idx].item(), "b", b[idx].item(), "g", g[idx].item())
