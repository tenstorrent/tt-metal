# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GR w_down matmul (prefill.gr: d = n16 [Sl, 8192] bf16 x wdi [8192, 288] bf16 -> fp32, HiFi4, fp32 dest acc, packer
L1 acc): device time per call of program configs vs the auto config, and whether each output is bitwise equal to the
auto one. Device profile (dprof6): ~172 us per call at Sl 128 and 256 (36 / 72 cores), x80 per prefill; it moves ~7 MB.

  tools/devrun.sh NAME 900 bash run.sh  (python models/autoports/qwen_qwen4_35b_a3b/tests/time_gr_matmul.py)
"""

from __future__ import annotations

import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import ck

N = 50


def main():
    mesh = open_mesh()
    try:
        g = mesh.compute_with_storage_grid_size()
        gx, gy = int(g.x), int(g.y)
        print(f"grid {gx} x {gy}")
        rep = ttnn.ReplicateTensorToMesh(mesh)
        torch.manual_seed(0)
        w = ttnn.from_torch(torch.randn(1, 1, 8192, 288) * 0.02, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=mesh, mesh_mapper=rep)  # fmt: skip
        f = ck("hifi4")
        for Sl in (128, 256, 1024, 2048):
            x = ttnn.from_torch(torch.randn(1, 1, Sl, 8192), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=mesh, mesh_mapper=rep)  # fmt: skip
            m = Sl // 32
            cfgs = [("auto", None)]
            for kw in (1, 2, 4, 8, 16, 32):
                # 2D: rows = m (capped by the grid height), columns 9 (one N tile each)
                if m <= gy and 9 <= gx:
                    cfgs.append((f"2d_m{m}x9_k{kw}", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                        compute_with_storage_grid_size=(9, m), in0_block_w=kw, out_subblock_h=1, out_subblock_w=1,
                        per_core_M=1, per_core_N=1, transpose_mcast=False, fused_activation=None)))  # fmt: skip
                # 1D mcast in0: 9 cores, each all M rows x one N tile
                cfgs.append((f"1d_in0_9c_k{kw}", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=(9, 1), in0_block_w=kw, out_subblock_h=1, out_subblock_w=1,
                    per_core_M=m, per_core_N=1, fuse_batch=True, fused_activation=None, mcast_in0=True)))  # fmt: skip
                # 1D mcast in1: rows split over cores (one M tile each), all 9 N tiles per core
                if m <= gx * gy:
                    cfgs.append((f"1d_in1_{m}c_k{kw}", ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                        compute_with_storage_grid_size=(gx, gy), in0_block_w=kw, out_subblock_h=1, out_subblock_w=1,
                        per_core_M=1, per_core_N=9, fuse_batch=True, fused_activation=None, mcast_in0=False)))  # fmt: skip
            ref = None
            for name, pc in cfgs:
                try:
                    run = lambda: ttnn.matmul(
                        x,
                        w,
                        dtype=ttnn.float32,
                        compute_kernel_config=f,  # noqa: E731
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        program_config=pc,
                    )
                    y = run()
                    ttnn.synchronize_device(mesh)
                    yt = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()
                    ttnn.deallocate(y)
                    if ref is None:
                        ref = yt
                    eq = torch.equal(yt, ref)
                    md = (yt - ref).abs().max().item()
                    t0 = time.perf_counter()
                    for _ in range(N):
                        ttnn.deallocate(run())
                    ttnn.synchronize_device(mesh)
                    dt = (time.perf_counter() - t0) / N
                    print(f"Sl {Sl} {name}: {dt * 1e6:.1f} us/call, bitwise {eq}, max |d| {md:.3g}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"Sl {Sl} {name}: FAILED {str(e).splitlines()[0][:120]}", flush=True)
            ttnn.deallocate(x)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
