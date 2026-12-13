"""Task 1770 (b): host-side figure for the fold of the LightX2V step adapter into the bf16 H3 weights.
Per sampled target: delta = alpha/rank * B @ A in fp32 (as models/tt_dit/experimental/lora/h3_adapter_loader.py:165),
fold = W.float() + delta, then the tree's rounding (pipeline_minimax_h3_turbo.py:81-84, stochastic, to bf16) and
round-to-nearest for comparison. Prints the rounding error against the delta. CPU only, no tree import.
usage: foldfig.py <out.txt> [block step, default 8]"""
import json, sys, torch
from safetensors import safe_open

M = "/home/smarton/models/minimax-h3/transformer"
AD = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_%s_768p_bf16.safetensors"
out = open(sys.argv[1], "w")
step = int(sys.argv[2]) if len(sys.argv) > 2 else 8


def say(s):
    print(s, flush=True)
    out.write(s + "\n")
    out.flush()


def stoch(t, g):
    bits = t.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=g)
    return ((bits + noise) & ~0xFFFF).view(torch.float32)


wmap = json.load(open(f"{M}/diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
ads = {}
for v in ("v1.3", "v1.2"):
    h = safe_open(AD % v, framework="pt")
    ads[v] = (h, float(h.metadata()["alpha"]))
keys = sorted(k[: -len(".lora_A.default.weight")] for k in ads["v1.3"][0].keys() if k.endswith(".lora_A.default.weight"))
blocks = sorted({int(k.split(".")[1]) for k in keys if k.startswith("transformer_blocks.")})
pick = set(blocks[::step]) | {blocks[-1]}
sel = [k for k in keys if k.startswith("transformer_blocks.") and int(k.split(".")[1]) in pick]
say(f"targets {len(keys)} blocks {len(blocks)} sampled blocks {sorted(pick)} sampled targets {len(sel)}")
say("cols: ver target | |d|/|W| | err/|d| stochastic nearest | frac |d|<ulp/2 | out err/|d x| random x, x in d's rows (stochastic)")
g = torch.Generator().manual_seed(0)
gx = torch.Generator().manual_seed(1)
acc = {}
for k in sel:
    with safe_open(f"{M}/{wmap[k + '.weight']}", framework="pt") as h:
        W = h.get_tensor(k + ".weight")
    wd = str(W.dtype)
    W = W.float()
    for v, (h, alpha) in ads.items():
        A = h.get_tensor(k + ".lora_A.default.weight").float()
        B = h.get_tensor(k + ".lora_B.default.weight").float()
        d = (alpha / A.shape[0]) * (B @ A)
        f = W + d
        es = stoch(f, g) - f
        en = f.to(torch.bfloat16).float() - f
        ulp = torch.pow(2.0, torch.floor(torch.log2(f.abs().clamp_min(1e-30))) - 7)
        small = (d.abs() < ulp / 2).float().mean().item()
        x = torch.randn(f.shape[1], 4, generator=gx)
        xr = A.t() @ torch.randn(A.shape[0], 4, generator=gx)
        r = [
            (d.norm() / W.norm()).item(),
            (es.norm() / d.norm()).item(),
            (en.norm() / d.norm()).item(),
            small,
            ((es @ x).norm() / (d @ x).norm()).item(),
            ((es @ xr).norm() / (d @ xr).norm()).item(),
        ]
        kind = k.split(".", 2)[2]
        acc.setdefault((v, kind), []).append(r)
        say(f"{v} {k} W={wd} | {r[0]:.4f} | {r[1]:.3f} {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f} {r[5]:.4f}")
        del A, B, d, f, es, en, ulp
for (v, kind), rows in sorted(acc.items()):
    t = torch.tensor(rows)
    m = t.median(0).values.tolist()
    x = t.max(0).values.tolist()
    say(f"MED {v} {kind} n={len(rows)} | {m[0]:.4f} | {m[1]:.3f} {m[2]:.3f} | {m[3]:.3f} | {m[4]:.3f} {m[5]:.4f} | max stoch {x[1]:.3f} rows-x {x[5]:.4f}")
for v in ads:
    t = torch.tensor([r for (vv, _), rows in acc.items() if vv == v for r in rows])
    m = t.median(0).values.tolist()
    say(f"ALL {v} n={len(t)} median: |d|/|W| {m[0]:.4f} err/|d| stochastic {m[1]:.3f} nearest {m[2]:.3f} frac small {m[3]:.3f} out random {m[4]:.3f} out rows {m[5]:.4f}")
say("DONE")
