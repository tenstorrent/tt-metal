import os
import sys

import torch

sys.path.insert(0, os.getcwd())
import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import DraftConfig
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights

G0 = "/home/ttuser/ssinghal/qwen4_program/g0"
cfg = DraftConfig.from_json(f"{G0}/draft")
raw = load_raw(f"{G0}/draft")
dev = open_dev(0)
per = cfg.vocab // 4
emb = torch.zeros(8, cfg.hidden, dtype=torch.bfloat16)
head = torch.zeros(per, cfg.hidden, dtype=torch.bfloat16)
rk = DraftFused(dev, shard_weights(raw, cfg, 4, 0), cfg, lanes=4, embed=emb, lm_head_shard=head, opts=FusedOpts())


def nb(t):
    n = 1
    for d in t.shape:
        n *= d
    return n * {ttnn.bfloat16: 2, ttnn.float32: 4, ttnn.uint32: 4}[t.dtype]


def tot(x):
    if isinstance(x, ttnn.Tensor):
        return nb(x)
    if isinstance(x, dict):
        return sum(tot(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(tot(v) for v in x)
    return 0


MB = 1e6
print("cfg", cfg.hidden, cfg.layers, "inter", rk.s.inter_per, "ngroups", cfg.ngroups, "per", per, "rank", cfg.rank)
print("fc", nb(rk.fc) / MB, "head", nb(rk.head) / MB, "sel_proj", nb(rk.sel_proj) / MB, "pred_cb", nb(rk.pred_cb) / MB)
L = rk.L[0]
F = rk.F[0]
print(
    "layer L0 weights:",
    {k: round(tot(L[k]) / MB, 3) for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "a_kp", "m_kp")},
)
print("layer F0 (fused copies):", {k: round(tot(F[k]) / MB, 3) for k in ("wqv", "a_kp", "m_kp")})
print("D5:", {k: round(tot(v) / MB, 3) for k, v in rk.D5.items()}, "rot_k", nb(rk.rot_k) / MB)
# matmul in1 bytes read per round in the fused path
per_layer = (
    tot(F["wqv"])
    + tot(L["wk"])
    + tot(L["wo"])
    + tot(L["wg"])
    + tot(L["wu"])
    + tot(L["wd"])
    + tot(F["a_kp"])
    + tot(F["m_kp"])
    + 2 * nb(rk.rot_k)
)
d5 = nb(rk.fc) + tot(rk.D5["wk"]) + tot(rk.D5["wv"]) + nb(rk.rot_k)
sel = nb(rk.head) + nb(rk.sel_proj)
print(
    f"per layer read {per_layer/MB:.2f} MB x5 = {5*per_layer/MB:.1f}; D5 {d5/MB:.1f}; selector head {sel/MB:.1f}; TOTAL {(5*per_layer+d5+sel)/MB:.1f} MB -> at 460 GB/s {(5*per_layer+d5+sel)/460e3:.0f} us, at 512 GB/s {(5*per_layer+d5+sel)/512e3:.0f} us"
)
print(
    f"  without head: {(5*per_layer+d5)/MB:.1f} MB -> {(5*per_layer+d5)/460e3:.0f} us;  head bf8 would be {sel/2/MB:.1f} MB"
)
rings = 2 * 5 * 4 * 2080 * 128 * 2
print("rings (K+V, 5 layers, 4 lanes) read by SDPA:", rings / MB, "MB (window part only 2048 of 2080)")
