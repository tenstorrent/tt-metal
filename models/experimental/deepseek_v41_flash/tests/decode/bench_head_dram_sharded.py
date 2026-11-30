# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Scratch: lm_head-shaped matmul (K = 4096, N = V / 4 bf4) generic interleaved vs DRAM-sharded, M = 1 and 4 rows."""

import time

import pytest
import torch
import ttnn


def _timed(device, fn, reps=30):
    fn()
    ttnn.synchronize_device(device)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    fn()
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ttnn.release_trace(device, tid)
    return 1e6 * (time.perf_counter() - t0) / reps


@pytest.mark.parametrize("device_params", [{"trace_region_size": 8 << 20}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("rows", [1, 4])
def test_head_dram_sharded(mesh_device, rows):
    dev = mesh_device
    K, V = 4096, 32320
    torch.manual_seed(0)
    w = torch.randn(K, V) * 0.02
    x = torch.randn(1, 1, rows, K)
    ref = (x @ w).float()
    dram_grid = dev.dram_grid_size()
    banks = dram_grid.x * dram_grid.y
    print("dram grid", dram_grid, "banks", banks, "compute grid", dev.compute_with_storage_grid_size())
    res = {}

    # generic (what DeepSeekV41LMHead.linear runs)
    wi = ttnn.from_torch(
        w.reshape(1, 1, K, V),
        dtype=ttnn.bfloat4_b,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    xi = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ck = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True
    )
    out = {}
    cfgs = {
        "hifi4_fp32": ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        ),
        "hifi2_fp32": ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        ),
        "lofi_fp32": ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        ),
        "lofi": ck,
    }
    base = None
    for name, cfg in cfgs.items():
        res["generic_" + name] = _timed(
            dev, lambda: out.__setitem__("g", ttnn.linear(xi, wi, compute_kernel_config=cfg))
        )
        gg = ttnn.to_torch(out["g"]).float()[..., :rows, :V]
        if base is None:
            base = gg
        pcc = torch.corrcoef(torch.stack([gg.flatten(), base.flatten()]))[0, 1].item()
        am = (gg.argmax(-1) == base.argmax(-1)).float().mean().item()
        print(f"{name}: pcc vs hifi4 {pcc:.6f}, max|diff| {(gg - base).abs().max().item():.4f}, argmax agree {am}")
    g = base
    ck = cfgs["lofi_fp32"]

    for cores in (banks, 2 * banks, 4 * banks, 8 * banks):
        n_tiles = -(-V // 32)
        unit = cores  # per_core_N integral over the compute cores; in1 shards over the banks
        import math

        lcm = cores * banks // math.gcd(cores, banks)
        n_pad = -(-n_tiles // lcm) * lcm
        Np = n_pad * 32
        wp = torch.zeros(K, Np)
        wp[:, :V] = w
        shard = ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid.x - 1, dram_grid.y - 1))}),
            (K, Np // banks),
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        wmem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard)
        try:
            wd = ttnn.from_torch(
                wp.reshape(1, 1, K, Np), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=wmem
            )
            grid = dev.compute_with_storage_grid_size()
            core_set = ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True)
            amem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(core_set, (32, K // cores), ttnn.ShardOrientation.ROW_MAJOR),
            )
            omem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(core_set, (32, Np // cores), ttnn.ShardOrientation.ROW_MAJOR),
            )
            xs = ttnn.to_memory_config(xi, amem)
            kt = K // 32 // cores
            bw = max(d for d in range(1, kt + 1) if kt % d == 0 and d <= 8)
            pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                in0_block_w=bw, per_core_M=1, per_core_N=Np // 32 // cores, fused_activation=None
            )
            res[f"dram_sharded_{cores}c"] = _timed(
                dev,
                lambda: out.__setitem__(
                    "d", ttnn.linear(xs, wd, program_config=pc, memory_config=omem, compute_kernel_config=ck)
                ),
            )
            d = ttnn.to_torch(out["d"]).float()[..., :rows, :V]
            pcc = torch.corrcoef(torch.stack([d.flatten(), g.flatten()]))[0, 1].item()
            print(f"cores {cores}: N pad {Np}, pcc vs generic {pcc:.5f}")
        except Exception as e:  # noqa: BLE001
            print(f"cores {cores}: failed {str(e)[:300]}")
    pcc = torch.corrcoef(torch.stack([g.flatten(), ref.flatten()]))[0, 1].item()
    print(f"generic pcc vs torch {pcc:.4f}")
    for k_, v in res.items():
        print(f"HEAD rows={rows} {k_}: {v:.1f} us ({K * V * 0.5625 / v / 1e3:.0f} GB/s)")


@pytest.mark.parametrize(
    "device_params",
    [{"trace_region_size": 8 << 20, "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY}],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
def test_head_per_row(mesh_device):
    """The same 4-row head matmul on each 1x4 row of the Galaxy."""
    K, V = 4096, 32320
    for row in range(8):
        sub = mesh_device.create_submesh(ttnn.MeshShape(1, 4), ttnn.MeshCoordinate(row, 0))
        rep = ttnn.ReplicateTensorToMesh(sub)
        w = ttnn.from_torch(
            torch.randn(1, 1, K, V) * 0.02,
            dtype=ttnn.bfloat4_b,
            layout=ttnn.TILE_LAYOUT,
            device=sub,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        x = ttnn.from_torch(
            torch.randn(1, 1, 4, K),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=sub,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        ck = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        us = _timed(sub, lambda: ttnn.linear(x, w, compute_kernel_config=ck))
        print(f"HEADROW row {row}: {us:.1f} us")
        ttnn.deallocate(w)
