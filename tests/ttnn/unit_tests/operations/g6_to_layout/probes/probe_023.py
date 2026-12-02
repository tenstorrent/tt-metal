import torch, ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import g6_to_layout

dev = ttnn.open_device(device_id=0)
torch.manual_seed(1)
for s in [(1, 1, 1, 256), (1, 1, 1, 32), (1, 1, 32, 32), (1, 1, 32, 256), (1, 2, 70, 208)]:
    x = torch.randn(s, dtype=torch.bfloat16) * 10
    t = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a = ttnn.to_torch(g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b))
    b = ttnn.to_torch(ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b))
    print("V", s, "ndiff", int((a.float() != b.float()).sum()), "of", a.numel())
ttnn.close_device(dev)
