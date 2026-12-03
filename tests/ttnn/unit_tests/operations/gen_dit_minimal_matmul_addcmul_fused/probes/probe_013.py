import torch, ttnn, sys

sys.path.insert(0, "tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused")
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)
import test_gen_dit_minimal_matmul_addcmul_fused_regimes as T

dev = ttnn.open_device(device_id=0)
grid = dev.compute_with_storage_grid_size()
to = lambda t, dt, mc=None: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
for shard in (None, "block"):
    for ch in (1, 2):
        pd.LINE_CHUNKS = ch
        tA = to(torch.randn(4096, 4096), ttnn.bfloat16)
        tB = to(torch.randn(4096, 4096), ttnn.bfloat16)
        R = torch.randn(4096, 4096)
        tR = to(R, ttnn.bfloat16, T._shard_mc(list(R.shape), shard, grid) if shard else None)
        G = torch.randn(1, 4096)
        tG = to(G, ttnn.bfloat16, T._shard_mc(list(G.shape), "width", grid) if shard else None)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([4096, 4096]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        geom, g, blk, _ = pd.plan(tA, tB, out, True, dev, tR, tG, None, ttnn.MathFidelity.HiFi2)
        print(
            "PLAN",
            shard,
            ch,
            g.grid_m,
            g.grid_n,
            blk,
            "budget",
            pd.l1_cb_budget(dev, [tA, tB, tR, tG]) if hasattr(pd, "l1_cb_budget") else "",
        )
        for t in (tA, tB, tR, tG, out):
            ttnn.deallocate(t)
ttnn.close_device(dev)
