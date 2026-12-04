import torch, ttnn
from ttnn.operations.g6_to_layout import g6_to_layout

dev = ttnn.open_device(device_id=0)
for s in [(1, 1, 1, 256), (1, 1, 1, 185), (1, 32, 64, 256)]:
    x = torch.randn(s, dtype=torch.bfloat16)
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    a = g6_to_layout(t, ttnn.TILE_LAYOUT)
    b = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
    pa = a.cpu().to_torch_with_padded_shape().view(torch.int16)
    pb = b.cpu().to_torch_with_padded_shape().view(torch.int16)
    la = ttnn.to_torch(a).view(torch.int16)
    lb = ttnn.to_torch(b).view(torch.int16)
    print(
        "V bf16",
        s,
        "logical diff",
        int((la != lb).sum()),
        "padded diff",
        int((pa != pb).sum()),
        "of",
        pa.numel(),
        "stock pad nonzero",
        int((pb != 0).sum()) - int((lb != 0).sum()),
    )
ttnn.close_device(dev)
