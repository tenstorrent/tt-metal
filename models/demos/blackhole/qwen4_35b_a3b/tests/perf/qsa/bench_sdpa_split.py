# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA: stock sparse_sdpa with each user's selection split over K virtual query tokens (key split without a custom kernel).

Token u*K+s attends to slice s of user u's selected keys. The partials are merged on the host: with an attention sink X far above every logit the op's
output is the UNNORMALIZED numerator times exp(-X) (out = N / (D + exp(X - m)) in the max-shifted domain), and a constant-1 value column (--ones 1: kv row
= [V(256) | 1 x 32 | K(256)], v_dim 288) returns the matching denominator, so out = sum_s N_s / sum_s D_s is exact for any K. One config per process.
"""
import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, pcc, trace_time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=1)
ap.add_argument("--sink", type=float, default=None)  # logit X (the op multiplies by scale; we pass X / scale)
ap.add_argument("--ones", type=int, default=0)
ap.add_argument("--chunk", type=int, default=96)
ap.add_argument("--width", type=int, default=0)  # per-token selection width; 0 = 2048 / K + 64
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--users", type=int, default=16)
ap.add_argument("--cap", type=int, default=8320)
ap.add_argument("--fid", default="HiFi4")
ap.add_argument("--fp32", type=int, default=1)
ap.add_argument("--secs", type=float, default=1.0)
ap.add_argument("--nopcc", type=int, default=0)
ap.add_argument(
    "--pattern", default="random"
)  # random | contig (first 2048 + 3 rows of every user: sequential pages) | block32 (64 random 32-row blocks)
a = ap.parse_args()

HEADS, LIVE, HD = 32, 8, 256
VD = HD + (32 if a.ones else 0)
D = VD + HD
users, C, ctx, K = a.users, a.cap, a.ctx, a.K
S = users * K
W = a.width or (2048 // K + 64)
g = torch.Generator().manual_seed(0)
dev = open_dev()
kv_t = torch.randn(users * C, D, generator=g).bfloat16()
if a.ones:
    kv_t[:, HD:VD] = 1.0
kv = ttnn.from_torch(
    kv_t.reshape(1, 1, -1, D),
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
idx_t = torch.full((S, W), 0xFFFFFFFF, dtype=torch.int64)
sel = []
for u in range(users):
    if a.pattern == "contig":
        toks = torch.arange(2048)
    elif a.pattern == "block32":
        blocks = torch.randperm(ctx // 32, generator=g)[:64]
        toks = (blocks[:, None] * 32 + torch.arange(32)).flatten()
    else:
        blocks = torch.randperm(ctx // 4, generator=g)[:512]
        toks = (blocks[:, None] * 4 + torch.arange(4)).flatten()  # 2048 tokens
    tail = torch.arange(ctx, ctx + 3)
    rows = u * C + torch.cat([toks, tail])
    sel.append(rows)
    per = 2048 // K
    for s in range(K):
        part = rows[s * per : (s + 1) * per]
        if s == K - 1:
            part = torch.cat([part, rows[2048:]])
        idx_t[u * K + s, : part.numel()] = part
q_t = torch.zeros(1, HEADS, S, D)
qu = torch.randn(1, LIVE, users, HD, generator=g) * 0.5
for u in range(users):
    for s in range(K):
        q_t[:, :LIVE, u * K + s, VD:] = qu[:, :, u]
q = ttnn.from_torch(
    q_t.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
idx = ttnn.from_torch(
    idx_t.reshape(1, 1, S, W).to(torch.int32),
    dtype=ttnn.uint32,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
scale = HD**-0.5
sink = None
if a.sink is not None:
    sink = ttnn.from_torch(
        torch.full((1, 1, 1, HEADS), a.sink / scale).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=getattr(ttnn.MathFidelity, a.fid),
    math_approx_mode=False,
    fp32_dest_acc_en=bool(a.fp32),
    packer_l1_acc=False,
)
cfg = dict(
    pattern=a.pattern, K=K, S=S, W=W, sink=a.sink, ones=a.ones, chunk=a.chunk, fid=a.fid, fp32=a.fp32, users=users
)
try:
    run = lambda: ttnn.transformer.sparse_sdpa(
        q,
        kv,
        idx,
        VD,
        kv_format=ttnn.transformer.SparseKVFormat.BF16,
        scale=scale,
        k_chunk_size=a.chunk,
        compute_kernel_config=ckc,
        attention_sink=sink,
    )
    if not a.nopcc:
        out = ttnn.to_torch(run()).float()  # [1,H,S,VD]
        cfg["out_absmax"] = float(out[0, :LIVE].abs().max())
        cfg["out_nan"] = bool(torch.isnan(out).any())
        p = []
        for u in (0, users // 2, users - 1):
            ks = kv_t[sel[u]].float()
            sc = (qu[0, :, u, :].float() @ ks[:, VD:].T) * scale
            ref = torch.softmax(sc, -1) @ ks[:, :HD]
            part = out[0, :LIVE, u * K : (u + 1) * K, :]  # [8,K,VD]
            if a.ones:
                mer = part[:, :, :HD].sum(1) / part[:, :, HD : HD + 1].sum(1)
            else:
                mer = part[:, 0, :HD]
            p.append(pcc(mer, ref))
        cfg["pcc_min"] = round(min(p), 6)
    res = trace_time(dev, lambda: run(), reps=5, secs=a.secs, min_windows=8, replays=3)
    gathered = users * 2051 * D * 2
    res.update(gather_MB=round(gathered / 1e6, 2), GBps=round(gathered / (res["median_us"] * 1e3), 1))
    cfg.update(res)
except Exception as e:  # noqa
    cfg["error"] = str(e).splitlines()[0][:300]
print(json.dumps(cfg), flush=True)
with open(a.out, "a") as f:
    f.write(json.dumps(cfg) + "\n")
ttnn.close_mesh_device(dev)
