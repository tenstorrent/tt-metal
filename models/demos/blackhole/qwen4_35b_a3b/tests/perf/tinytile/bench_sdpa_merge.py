# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-tinytile T1: cost of merging the K-split sparse_sdpa partials with STOCK ops (ONE chip via chips.sh, one config per process).

The K-split (b2-qsa sdpa_split, sink 40 + constant-1 value column, kv row [V(256)|1 x 32|K(256)], v_dim 288) turns each user into K virtual query tokens
(token u*K+s). out [1,32,S,288]: columns 0..255 = N_s e^-X, 256..287 = D_s e^-X, so out_u = sum_s out[..,:256] / sum_s out[..,256:257].
Merge chain A (matmul): block-indicator matmul [U,S] x [S,288] per head (sums over s) -> slice N / slice D -> divide (width broadcast) -> [1,32,U,256].
Reports: sdpa alone, merge alone, sdpa + merge, PCC of the merge vs torch on the sdpa output.

    chips.sh run b2-tinytile -- timeout -s TERM 120 python bench_sdpa_merge.py --out o.jsonl --users 2 --K 16
"""
import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, pcc, trace_time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--users", type=int, default=2)
ap.add_argument("--K", type=int, default=16)
ap.add_argument("--chunk", type=int, default=64)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--cap", type=int, default=8320)
a = ap.parse_args()
HEADS, LIVE, HD, VD = 32, 8, 256, 288
D = VD + HD
U, K, C = a.users, a.K, a.cap
S, W = U * K, 2048 // K + 64
dev = open_dev()
g = torch.Generator().manual_seed(0)
kv_t = torch.randn(U * C, D, generator=g).bfloat16()
kv_t[:, HD:VD] = 1.0
kv = ttnn.from_torch(
    kv_t.reshape(1, 1, -1, D),
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
idx_t = torch.full((S, W), 0xFFFFFFFF, dtype=torch.int64)
for u in range(U):
    blocks = torch.randperm(a.ctx // 4, generator=g)[:512]
    rows = u * C + torch.cat([(blocks[:, None] * 4 + torch.arange(4)).flatten(), torch.arange(a.ctx, a.ctx + 3)])
    per = 2048 // K
    for s in range(K):
        part = rows[s * per : (s + 1) * per]
        if s == K - 1:
            part = torch.cat([part, rows[2048:]])
        idx_t[u * K + s, : part.numel()] = part
q_t = torch.zeros(1, HEADS, S, D)
qu = torch.randn(1, LIVE, U, HD, generator=g) * 0.5
for u in range(U):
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
sink = ttnn.from_torch(
    torch.full((1, 1, 1, HEADS), 40.0 / scale).bfloat16(),
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)


def sdpa():
    return ttnn.transformer.sparse_sdpa(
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


fo = open(a.out, "a")


def rec(**k):
    k.update(U=U, K=K, S=S)
    print(json.dumps(k), flush=True)
    fo.write(json.dumps(k) + "\n")
    fo.flush()


o = sdpa()
ttnn.synchronize_device(dev)
rec(
    ev="sdpa_out", shape=list(o.shape), layout=str(o.layout), dtype=str(o.dtype), mem=str(o.memory_config().buffer_type)
)
o_t = ttnn.to_torch(o).float()  # [1,H,S,288]
part = o_t[0, :LIVE].reshape(LIVE, U, K, VD)
ref = part[..., :HD].sum(2) / part[..., HD : HD + 1].sum(2)  # [8,U,256]

# block-indicator [U,S]
ind = torch.zeros(1, 1, U, S)
for u in range(U):
    ind[0, 0, u, u * K : (u + 1) * K] = 1.0
ind_d = ttnn.from_torch(
    ind.expand(1, HEADS, U, S).contiguous().bfloat16(),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
hifi = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)


def merge_A(x):
    xt = ttnn.to_layout(x, ttnn.TILE_LAYOUT) if x.layout != ttnn.TILE_LAYOUT else x
    s_ = ttnn.matmul(
        ind_d, xt, compute_kernel_config=hifi, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )  # [1,32,U,288] sums over s
    n_ = ttnn.slice(s_, [0, 0, 0, 0], [1, HEADS, U, HD])
    d_ = ttnn.slice(
        s_, [0, 0, 0, HD], [1, HEADS, U, HD + 1]
    )  # one of the 32 identical columns (all-ones value columns)
    d1 = ttnn.reciprocal(d_)
    return ttnn.multiply(n_, d1)  # [1,32,U,256]: width-1 operand broadcast (PCC below)


try:
    m = merge_A(o)
    ttnn.synchronize_device(dev)
    mt = ttnn.to_torch(m).float()[0, :LIVE, :U, :HD]
    rec(ev="merge_pcc", chain="A", pcc=round(pcc(mt, ref), 6))
    t_m = trace_time(dev, lambda: merge_A(o), reps=5, secs=0.6, min_windows=8, replays=3)
    rec(ev="time", what="merge_A_alone", **t_m)
except Exception as e:  # noqa: BLE001
    rec(ev="fail", what="merge_A", err=str(e).strip().splitlines()[0][:300])
t_s = trace_time(dev, sdpa, reps=5, secs=0.6, min_windows=8, replays=3)
rec(ev="time", what="sdpa_alone", **t_s)
try:
    t_b = trace_time(dev, lambda: merge_A(sdpa()), reps=5, secs=0.6, min_windows=8, replays=3)
    rec(ev="time", what="sdpa_plus_merge_A", **t_b)
except Exception as e:  # noqa: BLE001
    rec(ev="fail", what="sdpa_plus_merge_A", err=str(e).strip().splitlines()[0][:300])
ttnn.close_mesh_device(dev)
