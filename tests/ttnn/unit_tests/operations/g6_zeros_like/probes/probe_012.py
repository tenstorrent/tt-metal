import torch, ttnn
from ttnn.operations.g6_zeros_like import g6_zeros_like, describe_plan

dev = ttnn.open_device(device_id=0)
cases = [
    ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((1, 3, 7), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 12, 128, 128), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((2, 33, 100), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((5, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
]
for shape, dt, lay, mc in cases:
    for opt in (False, True):
        x = ttnn.from_torch(torch.randn(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)
        o = (
            ttnn.from_torch(torch.full(shape, float("nan")), dtype=dt, layout=lay, device=dev, memory_config=mc)
            if opt
            else None
        )
        ours = g6_zeros_like(x, optional_tensor=o)
        nat = ttnn.zeros_like(x)
        a, b = ttnn.to_torch(ours), ttnn.to_torch(nat)
        same = (
            ours.shape == nat.shape
            and ours.padded_shape == nat.padded_shape
            and ours.dtype == nat.dtype
            and ours.layout == nat.layout
            and ours.memory_config() == nat.memory_config()
        )
        print(
            shape,
            dt,
            lay,
            mc.buffer_type,
            "opt" if opt else "new",
            "meta_eq",
            same,
            "nonzero",
            int((a != 0).sum()),
            int((a.float().view(torch.int32) if a.dtype == torch.float32 else a.view(torch.int16)).ne(0).sum()),
            "native_nz",
            int((b != 0).sum()),
            "regime",
            describe_plan(x)[0]["regime"],
            len(describe_plan(x)),
        )
ttnn.close_device(dev)
