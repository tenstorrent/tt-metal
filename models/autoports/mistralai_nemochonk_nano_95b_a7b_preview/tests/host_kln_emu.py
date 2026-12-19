# Host emulation of the landing-mode appended indexer key (fp8idx): which rounding / statistics chain reproduces the
# device kI rel per user of a test_mqa_decode log (argv[1]); "split" = klnx (hi / lo operands of the row-sum matmuls).
# double-rounding hypothesis for the landing-mode appended indexer key (fp8idx): which rounding chain reproduces the
# device's kI rel values per user (mqa_qfast log, land cases)
import re, sys, torch
sys.path.insert(0, "/home/ttuser/bringup-nemochonk-claude/tt-metal")
import types
_m = types.ModuleType("models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa")  # its __init__ imports ttnn
_m.__path__ = ["/home/ttuser/bringup-nemochonk-claude/tt-metal/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview/tt/mqa"]
sys.modules[_m.__name__] = _m
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.reference.model import fp8_qdq_groups
assert "ttnn" not in sys.modules, "ttnn imported (opens the boards): host-only script"
LOG = sys.argv[1]
q = lambda x: fp8_qdq_groups(x.float(), 128, floor=1e-10)
rel = lambda a, b: float((a - b).norm() / b.norm())
def r7(x):
    m, e = torch.frexp(x); return torch.ldexp(torch.round(m * 128) / 128, e)
def trunc(x):
    return (x.float().view(torch.int32) & ~0xFFFF).view(torch.float32)
blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
W = G.load_weights(blk)
cases, cur = [], None
for ln in open(LOG, errors="ignore"):
    m = re.match(r"case b(\d+) t=\[([-0-9, ]+)\] ncores=(.*)", ln)
    if m:
        cur = dict(land=ln.rstrip().endswith("land") or "'land'" in ln or ln.rstrip().endswith("land')"), ts=[int(x) for x in m.group(2).split(",")], obs={})
        cur["land"] = " land" in ln[-8:] or ln.rstrip().endswith("land")
        cases.append(cur); continue
    m = re.match(r"RES b\d+ u(\d+) t=(\d+): append kv maxdiff=\S+ kI rel=([0-9.]+)", ln)
    if m and cur is not None:
        cur["obs"][int(m.group(1))] = float(m.group(3))
seen = set()
tab = []
for c in cases:
    if not c["land"]:
        continue
    for u, t in enumerate(c["ts"]):
        if t < 0 or u not in c["obs"] or (u, t) in seen:
            continue
        seen.add((u, t))
        h = G.synthetic_h(W, t + 1, seed=u)
        h[t] = r7(h[t])
        kraw = h[t] @ W["i_wk"].T
        g, b = W["i_kn_w"], W["i_kn_b"]
        ref = q(G.layernorm(kraw, g, b).bfloat16().float())
        lnb = G.layernorm(kraw.bfloat16().float(), g, b)
        tf = lambda x: (x.float().view(torch.int32) & ~0x1FFF).view(torch.float32)  # tf32: 10 mantissa bits (truncated)
        x = kraw.float()
        s1, s2 = tf(x).sum(), tf(x * x).sum()
        mu, m2 = tf(s1) / 128, tf(s2) / 128
        rstd = torch.rsqrt(m2 - mu * mu + G.I_EPS)
        dev = (x - mu) * rstd * g.bfloat16().float() + b.bfloat16().float()
        mu2, m22 = s1 / 128, s2 / 128  # tf32 inputs, fp32 totals
        dev2 = (x - mu2) * torch.rsqrt(m22 - mu2 * mu2 + G.I_EPS) * g.bfloat16().float() + b.bfloat16().float()
        dev3 = G.layernorm(x, g.bfloat16().float(), b.bfloat16().float())  # bf16 gamma / beta only
        sp = lambda x: (tf(x), tf(x.float() - tf(x)))  # hi (tf32-exact) + lo
        def ssum(x):
            hi, lo = sp(x)
            return hi.sum() + lo.sum()
        t1, t2 = ssum(x), ssum(x * x)
        h1, l1 = sp(t1); h2, l2 = sp(t2)
        mu4, m24 = (h1 + l1) / 128, (h2 + l2) / 128
        dev4 = (x - mu4) * torch.rsqrt(m24 - mu4 * mu4 + G.I_EPS) * g.bfloat16().float() + b.bfloat16().float()
        v = dict(split=q(dev4.bfloat16().float()), fp32in_rne=q(G.layernorm(x, g, b).bfloat16().float()), bf16in=q(lnb.bfloat16().float()),
                 tf32stats=q(dev.bfloat16().float()), tf32in=q(dev2.bfloat16().float()), bf16gb=q(dev3.bfloat16().float()),
                 direct=q(G.layernorm(x, g, b)))
        tab.append((u, t, c["obs"][u], {k: rel(x, ref) for k, x in v.items()}))
        print(f"u{u} t={t}: obs {c['obs'][u]:.4f} | " + " ".join(f"{k} {r:.4f}" for k, r in tab[-1][3].items()), flush=True)
for k in tab[0][3]:
    hit = sum(abs(r[3][k] - r[2]) < 5e-5 for r in tab)
    print(f"MATCH {k}: {hit}/{len(tab)} users reproduce the device rel (+-5e-5)")
