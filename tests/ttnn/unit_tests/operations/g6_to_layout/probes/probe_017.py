import torch, ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import g6_to_layout

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for shp in [
    (1, 1, 1, 256),
    (1, 1, 32, 256),
    (1, 1, 2, 256),
    (1, 1, 1, 32),
    (1, 1, 64, 64),
    (1, 32, 64, 256),
    (1, 1, 33, 64),
]:
    for mc in [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG]:
        x = torch.randn(shp, dtype=torch.bfloat16) * 10
        t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)
        a = g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
        b = ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
        ta, tb = ttnn.to_torch(a), ttnn.to_torch(b)
        print(
            "SH",
            shp,
            mc.buffer_type,
            "ndiff",
            int((ta.float() != tb.float()).sum()),
            "of",
            ta.numel(),
            "torch_vs_native",
            float((x.float() - tb.float()).abs().max()),
            float((x.float() - ta.float()).abs().max()),
        )
ttnn.close_device(dev)
