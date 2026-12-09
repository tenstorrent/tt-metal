"""Device ablation of the l1_self kernel at pinned (src, dst) (perf tournament 1 breakdown).
floor = src == dst (kernel returns after the plan: launch + plan only). 11 launches per case,
signposted so the CSV rows can be split per case."""
import importlib
import pytest, torch, ttnn

PD = importlib.import_module("ttnn.operations.gen_move.gen_move_program_descriptor")
TILE = 1088
S = 8 * TILE
CASES = {"floor": (0, 0), "up_half": (0, 4), "up_full": (0, 8), "up_tile": (0, 1)}


def test_device_ablation(device):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [16 * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    y = ttnn.from_torch(
        torch.randn(1, 1, 8 * 16 * 32, 256).to(torch.bfloat16),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )
    prog = PD.build_program_for(S, grid)
    base = y.buffer_address()
    for case, (s, d) in CASES.items():
        ttnn.tracy_message(f"`TT_SIGNPOST: {case}`") if hasattr(ttnn, "tracy_message") else None
        for _ in range(12):
            ttnn.generic_op([y], prog.descriptor(base + s * TILE, base + d * TILE))
            ttnn.synchronize_device(device)
    ttnn.deallocate(y)
