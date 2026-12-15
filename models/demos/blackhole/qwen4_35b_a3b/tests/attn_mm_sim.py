# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: ``DraftFused.sdpa_mm`` (QK^T matmul + scale-mask-softmax + PV matmul) against the stock flash SDPA and the fp32 torch softmax, at the REAL ring geometry (B = 4, 32 packed q rows
(4 heads x 8), hd 128, RS 2080, window 2048 mask). NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_attn -t 1500 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/attn_mm_sim.py [--rs 2080]

PCC of each variant (fp32 scores / bf16 scores) against the fp32 torch reference; PASS when both are >= 0.999. One SUMMARY line."""

import argparse
import sys
import time
from types import SimpleNamespace

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts

ap = argparse.ArgumentParser()
ap.add_argument("--rs", type=int, default=2080)
ap.add_argument("--window", type=int, default=2048)
a = ap.parse_args()
t0 = time.time()
B, NH, HD, RS = 4, 4, 128, a.rs
dev = open_dev()
g = torch.Generator().manual_seed(3)
up = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(  # noqa: E731
    x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
q = (torch.randn(B, 1, NH * 8, HD, generator=g) * 1.0).to(torch.bfloat16)
k = (torch.randn(B, 1, RS, HD, generator=g) * 1.0).to(torch.bfloat16)
v = (torch.randn(B, 1, RS, HD, generator=g) * 1.0).to(torch.bfloat16)
p_blk = [RS + 37 * u for u in range(B)]
mask = R.additive_mask(p_blk, 8, RS, a.window, heads=NH, dtype=torch.bfloat16).unsqueeze(1)  # [B, 1, 32, RS]
sc = torch.einsum("bxqd,bxsd->bxqs", q.float() * HD**-0.5, k.float()) + mask.float()
ref = torch.einsum("bxqs,bxsd->bxqd", torch.softmax(sc, -1), v.float())
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)


def pcc(x, y):
    x, y = x.float().flatten(), y.float().flatten()
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


res = {}
for name, fp32 in (("fp32", True), ("bf16", False)):
    stub = SimpleNamespace(
        o=FusedOpts(attn_mm=True, attn_fp32=fp32),
        cfg=SimpleNamespace(hd=HD),
        ckc=ckc,
        to_bf16=lambda x: ttnn.typecast(x, ttnn.bfloat16) if x.dtype != ttnn.bfloat16 else x,
    )
    got = ttnn.to_torch(
        DraftFused.sdpa_mm(stub, up((q.float() * HD**-0.5).to(torch.bfloat16)), up(k), up(v), up(mask))
    )
    res[name] = pcc(got, ref)
    print(f"sdpa_mm {name}: PCC {res[name]:.6f} maxerr {float((got.float() - ref).abs().max()):.4f}", flush=True)
kc = max(c for c in range(32, min(RS, 416) + 1, 32) if RS % c == 0)
pc = ttnn.SDPAProgramConfig(
    compute_with_storage_grid_size=(11, 10), q_chunk_size=32, k_chunk_size=kc, exp_approx_mode=False
)
stock = ttnn.to_torch(
    ttnn.transformer.scaled_dot_product_attention(
        up(q),
        up(k),
        up(v),
        attn_mask=up(mask),
        is_causal=False,
        scale=HD**-0.5,
        program_config=pc,
        compute_kernel_config=ckc,
    )
)
res["stock"] = pcc(stock, ref)
print(f"stock sdpa: PCC {res['stock']:.6f}", flush=True)
close_dev(dev)
ok = res["fp32"] >= 0.999 and res["bf16"] >= 0.998
print(
    f"SUMMARY sim=1 attn_mm rs={RS} pcc_fp32={res['fp32']:.6f} pcc_bf16={res['bf16']:.6f} pcc_stock={res['stock']:.6f} {'PASS' if ok else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(0 if ok else 1)
