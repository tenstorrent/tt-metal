# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab E0: the per-route norm alone (rms_norm(y) * g[e] for 8 experts x R rows, H 8192), generic ttnn variants.

Input: the down output y [8, R, H] bf16 in DRAM (or, for 'ws', already width-sharded in L1 as a 1D matmul's output
would leave it). Variants (E0N_VARIANTS):
  pe      per expert: rms_norm([R, H], weight=g[e]) interleaved DRAM            (what test_e0_chip 'loop' does)
  all     one rms_norm over [8R, H] (no weight) + mul(g [8, 1, H] broadcast)    (what test_e0_chip 'batched' does)
  ws      per expert, [R, H] width-sharded in L1 over 64 cores (4 tiles a core), sharded rms_norm(weight=g[e])
          (the conversion DRAM -> L1 shards is a separate op, InterleavedToSharded); shards freed per expert
  bs      per expert, [R, H] block-sharded in L1 on 8 x gy cores (32 tiles of width a core, gy | R/32, <= 10),
          sharded rms_norm(weight=g[e]); conversion reported as 'convert' (InterleavedToSharded)
  man     generic ops on [8R, H]: square -> sum(dim=-1) -> rsqrt(s / H + eps) -> mul(y, r) -> mul(g)
Signposts "E0N R=.. <variant> it=N"; parse with e0_parse.py --norm.
"""
import os

import pytest
import torch
import ttnn

from models.demos.moe_block.lab_ergo.ergo_ref import pcc, route_norm

H, N_LOC, EPS = 8192, 8, 1e-6
N_ITERS = int(os.environ.get("E0_ITERS", "6"))

try:
    from tracy import signpost
except Exception:
    def signpost(*a, **k):
        pass


@pytest.mark.parametrize("R", [int(r) for r in os.environ.get("E0_R", "160,320,640").split(",")])
def test_e0_norm(device, R):
    variants = os.environ.get("E0N_VARIANTS", "pe,all,bs,ws,man").split(",")
    gen = torch.Generator().manual_seed(7)
    y = (torch.randn(N_LOC, R, H, generator=gen) * 3.0).bfloat16().float()
    g = 1.0 + 0.05 * torch.randn(N_LOC, H, generator=gen)
    ref = torch.stack([route_norm(y[e], g[e], EPS) for e in range(N_LOC)])

    dram = ttnn.DRAM_MEMORY_CONFIG
    ck = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=False)

    def dev(t, mem=dram):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)

    y_all = dev(y.reshape(N_LOC * R, H))
    y_b = dev(y)
    y_e = [dev(y[e]) for e in range(N_LOC)]
    g_e = [dev(g[e].unsqueeze(0)) for e in range(N_LOC)]
    g_b = dev(g.unsqueeze(1))
    # ws: 64 cores (8 x 8), 4 tiles of width each
    ws_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
    ws_mem = ttnn.create_sharded_memory_config(
        (R, H // 64), core_grid=ws_cores, strategy=ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True)
    ws_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(8, 8), subblock_w=4, block_h=R // 32, block_w=4, inplace=False)
    # bs: block-sharded [R, H] on 8 (width, 32 tiles each) x gy (rows) cores
    Mt = R // 32
    gy = max(d for d in range(1, 11) if Mt % d == 0)
    bs_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, gy - 1))})
    bs_mem = ttnn.create_sharded_memory_config(
        (R // gy, H // 8), core_grid=bs_cores, strategy=ttnn.ShardStrategy.BLOCK, use_height_and_width_as_shard_shape=True)
    bs_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(8, gy), subblock_w=4, block_h=Mt // gy, block_w=32, inplace=False)
    # sharded rms_norm wants gamma ROW_MAJOR [H/32, 32]
    g_rm = [ttnn.from_torch(g[e].reshape(H // 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=device, memory_config=dram) for e in range(N_LOC)]

    for v in variants:
        for it in range(N_ITERS):
            signpost(f"E0N R={R} {v} it={it}")
            keep = []
            if v == "pe":
                out = [ttnn.rms_norm(y_e[e], epsilon=EPS, weight=g_e[e], memory_config=dram, compute_kernel_config=ck)
                       for e in range(N_LOC)]
                got = lambda: torch.stack([ttnn.to_torch(o).float() for o in out])
            elif v == "all":
                n0 = ttnn.rms_norm(y_all, epsilon=EPS, memory_config=dram, compute_kernel_config=ck)
                o = ttnn.mul(ttnn.reshape(n0, (N_LOC, R, H)), g_b, memory_config=dram)
                out = [n0, o]
                got = lambda: ttnn.to_torch(out[1]).float()
            elif v == "ws":
                out, res = [], []
                for e in range(N_LOC):  # shards freed per expert (8 experts' shards at once do not fit L1)
                    ys = ttnn.to_memory_config(y_e[e], ws_mem)
                    o = ttnn.rms_norm(ys, epsilon=EPS, weight=g_rm[e], program_config=ws_pc, memory_config=ws_mem,
                                      compute_kernel_config=ck)
                    if it == 0:
                        res.append(ttnn.to_torch(o).float())
                    ttnn.deallocate(ys)
                    ttnn.deallocate(o)
                got = lambda: torch.stack(res)
            elif v == "bs":
                out, res = [], []
                for e in range(N_LOC):  # shards freed per expert (8 experts' shards at once do not fit L1)
                    ys = ttnn.to_memory_config(y_e[e], bs_mem)
                    o = ttnn.rms_norm(ys, epsilon=EPS, weight=g_rm[e], program_config=bs_pc, memory_config=bs_mem,
                                      compute_kernel_config=ck)
                    if it == 0:
                        res.append(ttnn.to_torch(o).float())
                    ttnn.deallocate(ys)
                    ttnn.deallocate(o)
                got = lambda: torch.stack(res)
            elif v == "man":
                sq = ttnn.square(y_all, memory_config=dram)
                s = ttnn.sum(sq, dim=-1, keepdim=True, memory_config=dram, compute_kernel_config=ck)
                r = ttnn.rsqrt(ttnn.add(ttnn.mul(s, 1.0 / H), EPS))
                n0 = ttnn.mul(y_all, r, memory_config=dram)
                o = ttnn.mul(ttnn.reshape(n0, (N_LOC, R, H)), g_b, memory_config=dram)
                out = [sq, s, r, n0, o]
                got = lambda: ttnn.to_torch(out[-1]).float()
            else:
                raise ValueError(v)
            ttnn.synchronize_device(device)
            if it == 0:
                p = pcc(got().reshape(ref.shape), ref)
                print(f"E0N_PCC R={R} {v}: {p:.6f}")
                assert p > 0.999
            for t in out + keep:
                ttnn.deallocate(t)
            ttnn.ReadDeviceProfiler(device)
        signpost(f"E0N end R={R} {v}")
