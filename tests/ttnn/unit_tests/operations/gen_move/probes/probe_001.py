import torch, ttnn
from eval.golden_tests.gen_move.helpers import raw_bytes

dev = ttnn.open_device(device_id=0)
grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(grid, [512, 32], ttnn.ShardOrientation.ROW_MAJOR),
)
y = ttnn.from_torch(
    torch.randn(1, 1, 4096, 256).bfloat16(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc
)
r = raw_bytes(y)
print("RAW", None if r is None else r.numel(), 128 * 8 * 1088, y.buffer_page_size())
ttnn.close_device(dev)
