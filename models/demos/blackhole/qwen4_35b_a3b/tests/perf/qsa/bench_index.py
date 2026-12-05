# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA: stock indexer_score_dsa at the Qwen4 per-chip shape (4 index heads, 16 users x 2112 compressed rows), ONE chip via chips.sh.
form=wide: q [1,4,32,128], k = flat cache [1,1,16*rows,128] (rows = users); form=batched: q [16,4,32,128], k [16,1,rows,128] (row 0 of each user live).
Sweeps program_config (k_chunk, head_group_size), fidelity, k dtype. One JSON line per config: trace us median/min, GB/s on key bytes."""
import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--form", default="wide")
ap.add_argument("--kchunk", default="32")
ap.add_argument("--hgs", default="1")
ap.add_argument("--fid", default="HiFi4")
ap.add_argument("--kdt", default="bf16")
ap.add_argument("--rows", type=int, default=2112)
ap.add_argument("--users", type=int, default=16)
ap.add_argument("--secs", type=float, default=0.6)
a = ap.parse_args()
dev = open_dev()
U, R = a.users, a.rows
g = torch.Generator().manual_seed(0)
kdt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[a.kdt]
k_t = torch.randn(U, 1, R, 128, generator=g).bfloat16()
tile = dict(layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
if a.form == "wide":
    k = ttnn.from_torch(k_t.reshape(1, 1, U * R, 128), dtype=kdt, **tile)
    q = ttnn.from_torch(torch.randn(1, 4, 32, 128, generator=g).bfloat16(), dtype=ttnn.bfloat16, **tile)
    gate = ttnn.from_torch(torch.full((1, 1, 32, 4), 128**-0.5).bfloat16(), dtype=ttnn.bfloat16, **tile)
    kw = dict(chunk_start_idx=U * R - 32)
else:
    k = ttnn.from_torch(k_t, dtype=kdt, **tile)
    q = ttnn.from_torch(torch.randn(U, 4, 32, 128, generator=g).bfloat16(), dtype=ttnn.bfloat16, **tile)
    gate = ttnn.from_torch(torch.full((U, 1, 32, 4), 128**-0.5).bfloat16(), dtype=ttnn.bfloat16, **tile)
    kw = dict(chunk_start_idx=R - 32)
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=getattr(ttnn.MathFidelity, a.fid),
    math_approx_mode=False,
    fp32_dest_acc_en=False,
    packer_l1_acc=False,
)
for kc in [int(x) for x in a.kchunk.split(",")]:
    for hgs in [int(x) for x in a.hgs.split(",")]:
        cfg = dict(form=a.form, kchunk=kc, hgs=hgs, fid=a.fid, kdt=a.kdt, rows=R, users=U)
        try:
            pc = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=kc, head_group_size=hgs)
            run = lambda: ttnn.experimental.indexer_score_dsa(
                q, k, gate, program_config=pc, compute_kernel_config=ckc, seq_shard_axes=[0], **kw
            )
            res = trace_time(dev, run, reps=5, secs=a.secs, min_windows=8, replays=3)
            kb = U * R * 128 * (2 if a.kdt == "bf16" else 1.0625)
            res["key_MB"] = round(kb / 1e6, 2)
            res["GBps_keys"] = round(kb / (res["median_us"] * 1e3), 1)
            cfg.update(res)
        except Exception as e:  # noqa
            cfg["error"] = str(e).splitlines()[0][:200]
        print(json.dumps(cfg), flush=True)
        open(a.out, "a").write(json.dumps(cfg) + "\n")
ttnn.close_mesh_device(dev)
