# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sweep sparse_matmul program configs for the routed experts on one Wormhole chip (stock ttnn, config-only).

Shapes are one chip's slice of a GLM-5.3-Flash MoE layer at TP4: 288 experts, gate_up [4096, 1024] and down
[512, 4096] in bfloat4_b.
* prefill: x [1, 1, C, 4096] against every expert (sparsity mask with ``GLM_SWEEP_ACTIVE`` experts on), as
  ``MoEEP._routed_block``;
* decode: the indexed form of ``MoEEP.decode_forward`` (8 expert slots, one 32-row tile).
Each config is timed over ``ITERS`` calls (synchronized) and checked against the baseline config's output (PCC).

    python models/experimental/glm53_flash_wh/scripts/sweep_sparse_matmul.py [prefill|decode|all]
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import time

import torch

import ttnn

TILE = 32
E, D, S = 288, 4096, 512  # experts, hidden, moe_intermediate / tp
ITERS = int(os.environ.get("GLM_SWEEP_ITERS", "10"))
C = int(os.environ.get("GLM_SWEEP_C", "128"))
ACTIVE = int(os.environ.get("GLM_SWEEP_ACTIVE", "250"))


def pcfg(m, n, grid, in0_block_w, sub_h=1, sub_w=1, max_cores=None):
    n_tiles = math.ceil(n / TILE)
    best, bx, by = 1, 1, 1
    limit = min(grid.x * grid.y, n_tiles, max_cores or 10**9)
    for cores in range(1, limit + 1):
        if n_tiles % cores:
            continue
        for cy in range(1, grid.y + 1):
            if cores % cy == 0 and cores // cy <= grid.x:
                if cores > best:
                    best, bx, by = cores, cores // cy, cy
                break
    per_n = n_tiles // best
    per_m = max(TILE, m) // TILE
    if per_n % sub_w or per_m % sub_h:
        return None
    return (
        ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(bx, by),
            in0_block_w=in0_block_w,
            out_subblock_h=sub_h,
            out_subblock_w=sub_w,
            out_block_h=per_m,
            out_block_w=per_n,
            per_core_M=per_m,
            per_core_N=per_n,
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        ),
        best,
    )


def ckc(dev, fid):
    return ttnn.init_device_compute_kernel_config(
        dev.arch(),
        math_fidelity={"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2}[fid],
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def timed(fn):
    out = fn()  # compile
    ttnn.synchronize_device(DEV)
    t = time.perf_counter()
    for _ in range(ITERS):
        ttnn.deallocate(out)
        out = fn()
    ttnn.synchronize_device(DEV)
    return out, (time.perf_counter() - t) / ITERS


def pcc(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def sweep_prefill(grid):
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(1, 1, C, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=DEV)
    w = ttnn.from_torch(torch.randn(1, E, D, 2 * S) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=DEV)
    mask = torch.zeros(1, 1, 1, E)
    mask[..., torch.randperm(E)[:ACTIVE]] = 1.0
    sp = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=DEV)
    ref = None
    print(f"prefill gate_up: C={C} experts active {ACTIVE}/{E}, [{D} x {2 * S}] bf4")
    for fid, kb, (sh, sw) in itertools.product(["hifi2", "lofi"], [4, 8, 16, 32], [(1, 1), (2, 1), (4, 1)]):
        r = pcfg(C, 2 * S, grid, kb, sh, sw)
        if r is None:
            continue
        cfg, cores = r
        try:
            out, dt = timed(
                lambda: ttnn.sparse_matmul(
                    x,
                    w,
                    sparsity=sp,
                    nnz=None,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    output_tile=ttnn.Tile([32, 32]),
                    program_config=cfg,
                    compute_kernel_config=ckc(DEV, fid),
                    dtype=ttnn.bfloat16,
                )
            )
        except Exception as e:  # noqa: BLE001
            print(f"  {fid:5s} kb={kb:2d} sub={sh}x{sw}: FAILED {str(e).splitlines()[0][:120]}")
            continue
        host = ttnn.to_torch(out)
        ref = host if ref is None else ref
        print(
            f"  {fid:5s} kb={kb:2d} sub={sh}x{sw} cores={cores}: {dt * 1e3:8.3f} ms  pcc vs base {pcc(host, ref):.5f}"
        )
        ttnn.deallocate(out)


def sweep_decode(grid):
    torch.manual_seed(0)
    k = 8
    x = ttnn.from_torch(torch.randn(1, 1, TILE, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=DEV)
    w_gu = ttnn.from_torch(
        torch.randn(1, E, D, 2 * S) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=DEV
    )
    w_dn = ttnn.from_torch(torch.randn(1, E, S, D) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=DEV)
    a_dn = ttnn.from_torch(torch.randn(1, k, TILE, S), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=DEV)
    sp = ttnn.from_torch(torch.zeros(1, 1, 1, E), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=DEV)
    ids = torch.randperm(E)[:k].to(torch.int32).reshape(1, 1, 1, k)
    idx = ttnn.from_torch(ids, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=DEV)
    for name, a, w, n, a_sparse in [("gate_up", x, w_gu, 2 * S, False), ("down", a_dn, w_dn, D, True)]:
        print(f"decode {name}: 8 indexed experts, N={n}")
        ref = None
        for fid, kb, mc in itertools.product(["hifi2", "lofi"], [4, 8, 16, 32], [None, 16]):
            if name == "down" and kb > S // TILE:
                continue
            r = pcfg(TILE, n, grid, kb, max_cores=mc)
            cfg, cores = r
            try:
                out, dt = timed(
                    lambda: ttnn.sparse_matmul(
                        a,
                        w,
                        sparsity=sp,
                        indices=idx,
                        is_input_a_sparse=a_sparse,
                        is_input_b_sparse=True,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        output_tile=ttnn.Tile([32, 32]),
                        program_config=cfg,
                        compute_kernel_config=ckc(DEV, fid),
                        dtype=ttnn.bfloat16,
                    )
                )
            except Exception as e:  # noqa: BLE001
                print(f"  {fid:5s} kb={kb:2d} cores<={mc}: FAILED {str(e).splitlines()[0][:120]}")
                continue
            host = ttnn.to_torch(out)
            ref = host if ref is None else ref
            print(f"  {fid:5s} kb={kb:2d} cores={cores}: {dt * 1e3:8.3f} ms  pcc vs base {pcc(host, ref):.5f}")
            ttnn.deallocate(out)


def sweep_sharded(grid):
    """Activations width-sharded in L1 over the matmul's cores (each core multicasts its K slice) instead of one
    DRAM-reading sender per expert."""
    torch.manual_seed(0)
    k = 8
    w = ttnn.from_torch(torch.randn(1, E, D, 2 * S) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=DEV)
    mask = torch.zeros(1, 1, 1, E)
    mask[..., torch.randperm(E)[:ACTIVE]] = 1.0
    sp_pre = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=DEV)
    sp_dec = ttnn.from_torch(torch.zeros(1, 1, 1, E), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=DEV)
    ids = torch.randperm(E)[:k].to(torch.int32).reshape(1, 1, 1, k)
    idx = ttnn.from_torch(ids, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=DEV)
    for name, m in [("prefill", C), ("decode", TILE)]:
        xt = torch.randn(1, 1, m, D)
        x_dram = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=DEV)
        for kb in [4, 8, 16, 32] if name == "prefill" else [2, 4, 8, 16, 32]:
            cfg, cores = pcfg(m, 2 * S, grid, kb)
            gx, gy = cfg.compute_with_storage_grid_size.x, cfg.compute_with_storage_grid_size.y
            shard_k = D // cores
            if (shard_k // TILE) % kb:
                continue
            mem = ttnn.create_sharded_memory_config(
                (m, shard_k),
                core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))}),
                strategy=ttnn.ShardStrategy.WIDTH,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            ref_args = (
                dict(sparsity=sp_pre, nnz=None)
                if name == "prefill"
                else dict(sparsity=sp_dec, indices=idx, is_input_a_sparse=False, is_input_b_sparse=True)
            )
            base, _ = timed(
                lambda: ttnn.sparse_matmul(
                    x_dram,
                    w,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    output_tile=ttnn.Tile([32, 32]),
                    program_config=cfg,
                    compute_kernel_config=ckc(DEV, "hifi2"),
                    dtype=ttnn.bfloat16,
                    **ref_args,
                )
            )
            ref = ttnn.to_torch(base)
            ttnn.deallocate(base)
            try:
                x_l1 = ttnn.to_memory_config(x_dram, mem)
                out, dt = timed(
                    lambda: ttnn.sparse_matmul(
                        x_l1,
                        w,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        output_tile=ttnn.Tile([32, 32]),
                        program_config=cfg,
                        compute_kernel_config=ckc(DEV, "hifi2"),
                        dtype=ttnn.bfloat16,
                        **ref_args,
                    )
                )
                print(
                    f"  {name} sharded-in0 kb={kb:2d} cores={cores}: {dt * 1e3:8.3f} ms  pcc vs dram-in0 "
                    f"{pcc(ttnn.to_torch(out), ref):.5f}"
                )
                ttnn.deallocate(out)
                ttnn.deallocate(x_l1)
            except Exception as e:  # noqa: BLE001
                print(f"  {name} sharded-in0 kb={kb:2d}: FAILED {str(e).splitlines()[0][:160]}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    DEV = mesh.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, 0))
    grid = DEV.compute_with_storage_grid_size()
    print(f"grid {grid.x}x{grid.y}")
    if what in ("prefill", "all"):
        sweep_prefill(grid)
    if what in ("decode", "all"):
        sweep_decode(grid)
    if what in ("sharded", "all"):
        sweep_sharded(grid)
    ttnn.close_mesh_device(mesh)
