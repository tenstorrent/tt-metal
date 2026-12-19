"""common.all_reduce (reduce_scatter with L1_SMALL semaphores + all_gather) vs stock ttnn.all_reduce on the prefill
shapes: bit-identical outputs, and no L1 bytes left allocated per new shape (the stock op leaves 4 x 64 B per bank
per new reduce_scatter program, the served static-CB clash). Prints RES lines and PASS / FAIL; exits 1 on FAIL."""
import os
import sys

import torch

import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, open_mesh, to_torch_concat


def l1_alloc(mesh):
    return int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank)


def main():
    mesh = open_mesh(l1_small_size=int(os.environ.get("L1_SMALL", 24576)))
    fails = []
    try:
        cases = [(32, 3072, ttnn.bfloat16), (64, 3072, ttnn.bfloat16), (96, 3072, ttnn.bfloat16), (128, 3072, ttnn.bfloat16), (1120, 3072, ttnn.bfloat16),
                 (8192, 3072, ttnn.bfloat16), (32, 768, ttnn.float32), (160, 768, ttnn.float32), (192, 768, ttnn.float32), (1120, 768, ttnn.float32),
                 (4096, 768, ttnn.float32)]
        gen = torch.Generator().manual_seed(0)
        for T, D, dt in cases:
            x = torch.randn(4, 1, T, D, generator=gen)
            t = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh,
                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
            a0 = l1_alloc(mesh)
            new = common.all_reduce(t)
            a1 = l1_alloc(mesh)
            stock = ttnn.all_reduce(t, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    topology=ttnn.Topology.Ring)
            a2 = l1_alloc(mesh)
            n, s = to_torch_concat(new, 0), to_torch_concat(stock, 0)
            same = torch.equal(n, s)
            err = (n - x.sum(0, keepdim=True).float()).abs().max().item()
            print(f"RES T {T} D {D} {dt}: bit-identical {same} (max |new - fp32 sum| {err:.3g}); "
                  f"L1 bytes/bank left by new {a1 - a0}, by stock {a2 - a1}", flush=True)
            if not same:
                fails.append(f"T{T}D{D} not identical")
            if a1 != a0:
                fails.append(f"T{T}D{D} new left {a1 - a0} B L1")
            for z in (t, new, stock):
                ttnn.deallocate(z)
    finally:
        close_mesh(mesh)
    print("RES allreduce_l1small", "PASS" if not fails else f"FAIL {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
